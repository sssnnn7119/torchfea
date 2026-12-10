# C++ facade over the C API

The classes in `cpp/include/torchfea/` call the public functions in
`include/torchfea.h`. They use namespace `torchfea::cpp` and link the shared
`torchfea` library. Their implementation includes no private kernel headers.
Tensors are ordinary `torch::Tensor` values in the same LibTorch runtime.

Build the facade and its pressure example from the repository root:

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --target pressure_test_cpp
build/native/example/cpp/pressure_test_cpp example/models/C3D4.inp build/result.npz build/sensitivity.csv cpu
```

`TORCHFEA_BUILD_CPP` defaults to `ON` when the C API is built. An application
inside the same CMake project links `torchfea_cpp`:

```cmake
add_executable(my_analysis main.cpp)
target_link_libraries(my_analysis PRIVATE torchfea_cpp)
```

After `cmake --install build/native --prefix /your/prefix`, another CMake
project can use the installed SDK:

```cmake
find_package(TorchFEA CONFIG REQUIRED)
target_link_libraries(my_analysis PRIVATE TorchFEA::torchfea_cpp)
```

Use `CMAKE_PREFIX_PATH` to locate the installation and activate the matching
PyTorch/LibTorch environment. The same discovery rules as the kernel build
apply; the source code contains no machine-specific SDK path.

```cpp
#include <torchfea/torchfea.h>

using namespace torchfea::cpp;

const auto deck = FeaInp::from_inp("example/models/C3D4.inp");
const auto controller = deck.to_controller();
const auto assembly = controller.get_assembly();
StaticOptions options;
options.m_tol_error = 1e-8;
const StaticImplicitSolver solver(options);
controller.set_solver(solver);
```

The complete solve and sensitivity sequence is in
[`example/cpp/pressure_test.cpp`](../example/cpp/pressure_test.cpp).

Facade objects are shared references. Copying one retains the same native
object. Registrations retain their own native ownership, so temporaries can be
passed directly to `add_load`, `add_boundary` and similar methods. `close()`
releases the current facade reference; its other copies and registered model
objects remain alive. Failed operations throw `Error`, preserving the C API
status and diagnostic. Explicit `adopt()` and `retain()` factories support
interoperability with owned and borrowed C handles respectively.

Registry getters return the declared base wrapper. For example, use
`element.get_material("elastic").as<LinearElastic>()` when accessing a concrete
material's additional methods. Those methods validate the underlying native type.

Tensor getters retain storage and upstream autograd history. `prepare_autograd`
exposes the result's local displacement leaf; `get_vjp` propagates a scalar
objective through equilibrium to live caller inputs. Sensitivity callbacks take
normal facade objects and live Tensors. Callback exceptions are rethrown after
returning through the C ABI. Ordinary and Jacobian sensitivity gradients are
detached, matching the kernel contract.

Part registries are enumerable through `get_element_count/name`,
`get_node_set_count/name`, `get_element_set_count/name` and
`get_surface_set_count/name`. Instances expose their part name, linked part,
placement and optional enabled state. Solid classes inherit `Element3D`;
`part.get_element(name).as<Element3D>()` exposes deformation gradients, energy
density, first Piola stress and Cauchy stress. `BaseElement` provides element
labels, connectivity, integration-point positions and reference-volume weights.
Topology and pose getters return independent snapshots; physical-field outputs
retain their autograd history. See the [inspection contracts](../docs/C_API.md#mesh-inspection-and-integration-point-results)
for layouts, initialization requirements and local/global frame conversions.

`generate_bindings.py` reads the C header and generates the per-class C++ files,
the ctypes class declarations and ABI signatures. After changing the C API, run
`python cpp/generate_bindings.py` from the root; generation requires
`clang-format` and uses `cpp/.clang-format`. Hand-written ownership, array and
callback adapters stay separate from generated declarations.
