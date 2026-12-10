# TorchFEA C API

The shared `torchfea` library exposes the static finite-element kernel through
[torchfea.h](../include/torchfea.h). The public header is C99-compatible and can
be included from C or C++. It does not expose LibTorch, STL containers, C++
references or exceptions. Exported model operations use
`torchfea_function_<native-class-name>_<snake_case-operation>`. Constructors use
`torchfea_create_<snake_case-class-name>` and destruction functions use
`torchfea_destroy_<snake_case-class-name>`. Option structures and their default
initializers share the `torchfea_options_` prefix, such as
`torchfea_options_static` and `torchfea_options_static_default`.

Typed language facades live in [`cpp/`](../cpp/README.md) and
[`python/`](../python/README.md). The C++ facade owns C handles through RAII;
the Python facade uses `ctypes` with generated prototypes for the complete ABI.
Both preserve live Tensor graphs in the shared LibTorch runtime. The Python
TensorImpl capsule bridge is implemented by `Tensor_from_tensor_impl` and
`Tensor_get_tensor_impl`; their pointers must originate in the matching runtime.

Business function names follow renamed native classes, for example
`torchfea_function_FeaInp_from_inp` and
`torchfea_function_MaterialsBase_strain_energy_density_c3`. Their handle types are
`torchfea_handle_fea_inp` and `torchfea_handle_materials_base`. Create an INP handle
with `FeaInp_from_inp` or `FeaInp_from_controller` and release it with `torchfea_destroy_fea_inp`.

## Build and link

Activate an environment containing PyTorch, or configure a standalone LibTorch
SDK through CMake's normal package search. No machine-specific paths are stored
in the project:

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
```

`TORCHFEA_BUILD_CAPI` defaults to `ON`. The build produces `libtorchfea.so` on
Linux, `libtorchfea.dylib` on macOS, or `torchfea.dll` and an import library on
Windows. CMake's `torchfea` target publishes the public include directory, so an
application in the same build needs only:

```cmake
add_executable(my_analysis main.c)
target_link_libraries(my_analysis PRIVATE torchfea)
```

The [C pressure example](../example/c/pressure_test.c) is built as
`pressure_test_c` when `TORCHFEA_BUILD_EXAMPLES` is enabled. With a
single-configuration generator, run from the repository root:

```sh
build/native/pressure_test_c example/models/C3D4.inp build/result.npz build/sensitivity.csv cpu
```

The C API example and [kernel example](../example/kernel/pressure_test.cpp) use the same model,
solver settings, command-line arguments, objective and output columns.
Both import the single part and create its instance with explicit zero
translation and zero rotation.
The example defaults to CPU float64, defines pressure and a fixed base, and
couples `surface_0_Head` to a reference point at (0, 0, 80). Following the Python
gradient example, it uses `GC[-2]` (the reference point's y rotation) as the
objective and `final_model.nodes`, with shape `[node, 3]`, as the design Tensor.
The apply callback directly assigns this Tensor to the single part. The CSV
contains each node's coordinates and `dRy/dx`, `dRy/dy`, `dRy/dz`; node indices
are zero-based. The result path is optional, and the CSV path defaults to
`build/pressure_sensitivity.csv`. The fourth argument selects the device (`cpu` by
default, or `cuda:0` for the first GPU). Both versions initialize the layout
on CPU, move the model to the selected device, and solve before differentiation.
With a multiconfiguration generator, select the
executable under the chosen configuration directory.

Install the public header and shared library with:

```sh
cmake --install build/native --config Release --prefix /your/install/prefix
```

The installation contains `include/torchfea.h`, the shared library under the
platform library/runtime directory, and the Windows import library when
applicable. LibTorch and its device runtime are external dependencies and are
not copied into this installation. Configure the calling process's loader
search path to find them (`PATH` on Windows, `LD_LIBRARY_PATH` on Linux, or the
appropriate loader paths on macOS). A shared-runtime C++ adapter must use the
same LibTorch libraries and compatible compiler/C++ ABI as this library.

## Handles, errors and buffers

Opaque handles follow `torchfea_handle_<class_name>`, with the class name in
snake_case. Model handles include `torchfea_handle_fea_controller`,
`torchfea_handle_assembly`, `torchfea_handle_static_implicit_solver`, `torchfea_handle_pressure` and
`torchfea_handle_boundary_condition`. Constructors return the corresponding concrete
handle; registry getters return the appropriate base-class handle. For example,
`torchfea_function_Assembly_get_load` returns `torchfea_handle_base_load`.

Class-specific model handle names are aliases of one opaque representation, so
derived objects can be passed directly to inherited/base-class operations in C.
The library checks the actual native class at runtime. The aliases describe the
interface without adding C inheritance conversions or changing shared ownership.
Surface subclasses follow the same convention. Other handle types include
`torchfea_handle_tensor`, `torchfea_handle_static_result`, `torchfea_handle_sparse_solver` and
`torchfea_handle_fea_inp`.

For example, the C pressure program declares:

```c
torchfea_handle_fea_controller *controller = NULL;
torchfea_handle_assembly *assembly = NULL;
torchfea_handle_static_implicit_solver *solver = NULL;
torchfea_handle_pressure *pressure = NULL;
torchfea_handle_boundary_condition *boundary = NULL;
```

Each successful constructor or getter returning a handle transfers one owned
wrapper to the caller. Release it with its destroy function. For model handles,
`torchfea_destroy_serializable` also accepts every subclass. Registrations and
setters retain their own shared object/Tensor references: releasing the caller's
wrapper does not remove an object from its assembly. `retain` creates another
owned wrapper. `destroy(NULL)` is safe; using a destroyed wrapper is invalid.

Callbacks receive borrowed wrappers valid only during the callback. Destroying
such a wrapper is rejected. Use `retain` if the callback needs an owned wrapper.
An objective callback transfers one owned Tensor wrapper through its output;
the adapter consumes it on both success and failure.

Every fallible entry point returns `torchfea_status`. Exceptions are translated
to status codes. On failure, call `torchfea_function_Runtime_get_last_error()` before
another API operation changes the diagnostic. The returned message is borrowed,
thread-local, and truncated to the fixed error-buffer capacity if necessary.
Successful calls clear the current thread's diagnostic. A callback failure is
reported as `TORCHFEA_CALLBACK_ERROR`.

Pointer outputs are reset to NULL and scalar outputs to zero on failure. The
VJP gradient array is cleared in full before validation. Output storage must
not overlap inputs or other output slots. String functions support a size query
with `(NULL, 0, &required)`; the required capacity includes the NUL terminator.
An undersized string buffer returns `TORCHFEA_BUFFER_TOO_SMALL` and still reports
the required size. No library-allocated string needs freeing.

UTF-8 strings and paths are copied during the call. Input arrays must remain
valid for the duration of the call. Calls that mutate the same model, result,
or aliased Tensor storage require synchronization by the caller. Callbacks run
synchronously on the calling thread and must not throw across the C ABI.

## Model construction and solving

Set `torchfea_function_Runtime_set_default_dtype(TORCHFEA_FLOAT64)` before constructing
models. Then either import an INP mesh using `torchfea_function_FeaInp_from_inp` and
`to_controller`, or construct the model directly:

1. Create a controller, assembly and static solver; attach the latter two to the
   controller with `set_assembly` and `set_solver`.
2. Create a Part from a floating `[node, 3]` Tensor. Construct solid blocks from
   int64 element labels and zero-based connectivity, assign materials, and add
   blocks and named selections to the part.
3. Register the part, instances and optional reference points in the assembly.
4. Add loads, displacement boundaries and coupling constraints.
5. Call `torchfea_function_FEAController_solve` and inspect `torchfea_function_StaticResult_get_converged`.
6. Retrieve coordinates/Jacobians or save the model and result separately.

INP solver import accepts part-based solid meshes with elastic or compressible
Neo-Hookean sections. Static job export and solver import have separate
supported mappings.

Initialize `torchfea_options_static` with
`torchfea_options_static_default` before overriding fields.
Passing NULL to the solver constructor selects native defaults. Contact and
self-contact have separate default-option functions.

`TORCHFEA_OK` from a solve means the call completed, including a solve that
returns a nonconverged last accepted load state. Check the result flag. The
controller path also assigns model hashes used by persistence; the lower-level
`torchfea_function_StaticImplicitSolver_solve` requires an initialized solver and does not assign
controller identities.

There is one model identity, obtained through
`torchfea_function_FEAController_get_model_hash` and stored on results as
`model_hash`. It includes geometry, mesh connectivity, materials, sets and
object types and associations. Load parameter tensors, work-condition enabled
flags, and all solver settings and state are excluded. To use a saved result,
compare its model hash, restore its work condition with
`torchfea_function_Assembly_set_work_conditions`, then rebuild the assembly's
coordinate layout before using the saved `GC`. Results store the work condition
separately from the model identity.

Coordinate layout belongs to `Assembly`, while live `GC` and `RGC` belong to
`BaseSolver`. Query a solver's retained state with `torchfea_function_BaseSolver_get_gc`,
`torchfea_function_BaseSolver_get_rgc_count` and `torchfea_function_BaseSolver_get_rgc`. Multiple solvers can share
an assembly while retaining different coordinate states. `torchfea_function_StaticResult_get_gc`
continues to retrieve an independent equilibrium snapshot. The earlier draft
`Assembly_get_gc` entry point has been replaced by `torchfea_function_BaseSolver_get_gc`.

Binding an initialized assembly to a solver creates fresh initial coordinates.
When `solve` receives NULL for the initial coordinates, it projects that solver's
retained full coordinates through the assembly's current free-coordinate masks.
Pass an explicit initial Tensor to change the starting state. Set the controller
solve's `initialize` flag to zero to retain the solver state between solves.

To recover full nodal displacements, query `torchfea_function_Assembly_get_rgc_count`, allocate
that many Tensor slots, and call `torchfea_function_Assembly_gc_to_rgc` with the result's reduced
coordinates. `torchfea_function_BaseObj_get_rgc_index` identifies the block belonging to each
instance or reference point. Destroy every returned Tensor wrapper after use.
`torchfea_function_Assembly_rgc_to_gc` performs the reverse packing. Initialized face blocks can
be retained with `torchfea_function_Part_get_surface` for normals, quadrature or triangulation.

Node sets use zero-based node rows. Material subset indices are zero-based
rows within a block. Surface selections pair **element labels** with zero-based
local face numbers. These index domains are distinct. For manually authored
meshes, the exterior surface can be supplied explicitly as the `extern` surface
set. The C API uses the kernel's existing mesh and archive semantics.

The API includes all six solid and four surface types, the eight material
models, reference-point springs and joints, pressure/body/point loads, penalty
DoFs, contact, work conditions, sparse solvers, and INP/NPZ operations. See the
public header for signatures and the [pure C integration test](../tests/cpp/test_capi.c)
for a complete tetrahedral model and material sensitivity callbacks.

## Mesh inspection and integration-point results

`Part_get_element_count/name`, `Part_get_node_set_count/name`,
`Part_get_element_set_count/name` and `Part_get_surface_set_count/name` enumerate
registered entries. Indices are zero-based and follow the native registration
order. Name getters use the standard UTF-8 size-query protocol. The
`Part_get_exterior_surface` and `Part_set_exterior_surface` functions access the
exterior-set key without changing the named sets.

`BaseElement_get_element_labels` and `BaseElement_get_connectivity` return
independent Tensor snapshots. Connectivity contains zero-based node rows;
element labels belong to a separate numbering domain. Changing these snapshots
does not modify native topology or invalidate assembly caches.

`Instance_get_part_name`, `Instance_get_translation`, `Instance_get_rotation`
and `Instance_get_rotation_matrix` describe the placement. Translation and
rotation are `[3]`; rotation is an exponential-coordinate vector in radians.
The `[3, 3]` matrix maps local vectors to global vectors and is the identity for
zero rotation. Pose Tensors are independent copies. `Instance_get_part` returns
an owned retained part handle after assembly initialization has resolved its
name. `BaseObj_get_enabled` reports `-1`, `0` or `1` for unset, disabled and
enabled; the C++ and Python facades expose `optional<bool>` and `bool | None`.

All solid facade classes now inherit `Element3D`, which inherits `BaseElement`.
The following queries preserve Tensor dtype, device and autograd history:

| Public method | Tensor layout and meaning |
| --- | --- |
| `BaseElement_get_gaussian_points(nodes)` | `[G, E, 3]` positions in the supplied nodal coordinate frame |
| `BaseElement_get_gaussian_weights()` | `[G, E]` reference-volume integration weights |
| `Element3D_get_deformation_gradient(displacement)` | `[G, E, 3, 3]` deformation gradient F |
| `Element3D_get_strain_energy_density(displacement)` | `[G, E]` energy per reference volume |
| `Element3D_get_first_piola_stress(displacement)` | `[G, E, 3, 3]` first Piola stress P, with spatial then reference axes |
| `Element3D_get_cauchy_stress(displacement)` | `[G, E, 3, 3]` Cauchy stress P F^T / det(F) |

Names in this table follow the `torchfea_function_` prefix. `G` is the
quadrature-point axis and `E` is the connectivity-row axis. Initialize the part
before reading weights or evaluating physical fields, and reinitialize after
replacing its reference nodes. Supply **local nodal displacements**, rather than
deformed positions. For an instance rotation R, convert global displacements
with `U_local = U_global @ R`, and rotate local Cauchy stress to the global frame
with `R @ sigma_local @ R.T`. Cauchy stress rejects nonpositive det(F). These
queries use the existing constitutive algorithms and do not change the model,
work condition or solver state.

## Tensor storage and automatic differentiation

`torchfea_create_tensor` copies a contiguous host buffer to independent storage. Shape
and dtype determine the exact source byte count; NULL data is allowed only for
zero elements. Rank zero creates a scalar. Use `torchfea_function_Tensor_get_metadata`,
`torchfea_function_Tensor_copy_shape`, and `torchfea_function_Tensor_copy_data` for explicit host exchange. Data
copies detach only the temporary copy, leaving the source graph unchanged.

Tensor getters and setters retain the original Tensor handle. They preserve
storage aliases, device, dtype and autograd history. `clone` creates independent
storage with a derivative relationship; `detach` shares storage and drops its
upstream history. Do not mutate values needed by a retained backward graph.

Load parameters must keep their native shape. For example, pressure is stored
as a one-entry vector `[1]`, while a reference-point force has three entries.
Read `torchfea_function_BaseLoad_get_parameters` before replacing an entire parameter Tensor.
Reinitialize the assembly after changes to geometry or layout, and use
`change_device` for model-wide device transfers.

A compiled adapter sharing the LibTorch runtime can exchange live Tensors with:

- `torchfea_function_Tensor_from_libtorch`: pass the address of a live C++ `torch::Tensor`, not its
  data pointer. The adapter retains the same Tensor and its upstream graph.
- `torchfea_function_Tensor_to_libtorch`: pass the address of an already constructed C++
  `torch::Tensor` receiving the retained handle.

The `void *` bridge arguments describe C++ objects only at this adapter boundary;
ordinary C callers use opaque handles and buffer exchange. Native model
extensions similarly use `torchfea_function_Serializable_from_native`/`to_native` with the address
of `std::shared_ptr<torchfea::Serializable>`. Constructors and Tensor arithmetic
can also be called entirely from C. Raw-buffer exchange with an independent AD
engine does not transfer that engine's graph.

## Sensitivities and caller graphs

There are two sensitivity workflows.

**Native callback workflow.** `torchfea_function_StaticImplicitSolver_get_sensitivity`,
`get_jacobian_sensitivity`, and `get_jacobian_sensitivity_multistep` retain the
kernel's design-leaf and adjoint algorithms. The apply callback maps the provided
local design Tensor to assembly parameters. The objective callback reads the
provided result states and returns a scalar live Tensor. A callback that updates
load parameters is applied to each state's work condition in the multistep path.
These operations return detached total gradients with the design shape; their
native cleanup releases the local result/model graphs and stored factors.
An independent AD engine can use the returned boundary gradient as a VJP seed
for its own upstream mapping. Jacobian objectives use the dedicated Jacobian
sensitivity operations rather than differentiating an opaque linear solve.

**Live caller graph workflow.** For an objective constructed outside the kernel:

1. Construct the boundary parameters from caller variables, for example
   `d = 1 + x.square()`, and import the live non-leaf Tensor through the shared
   runtime bridge. Store it on the relevant material/load.
2. Solve equilibrium. Call `torchfea_function_StaticResult_prepare_autograd` to create a fresh
   displacement leaf and retrieve that live Tensor.
3. Build a scalar objective from the prepared displacement and the caller
   parameters, for example `L = u.square().sum() + d`.
4. Call `torchfea_function_StaticImplicitSolver_get_vjp` with `derivative_order = 1`, passing the
   objective and the original `x` or boundary `d` as gradient targets.

The VJP solves the transposed tangent system and combines explicit design terms
with implicit equilibrium contributions. It preserves the caller's upstream
Tensor references and returns detached first derivatives. An independent engine
can request the boundary gradient and continue propagation itself. The
`retain_graph` flag controls repeated differentiation. Higher derivative orders
explicitly return `TORCHFEA_UNSUPPORTED`; this first-order VJP does not silently
promise a higher-order differentiable solve.

The [shared-runtime acceptance test](../tests/cpp/test_capi_autograd.cpp) checks
`d*u + u^3 = p` with `d = 1 + x^2` and `L = u^2 + d`, including the analytic
upstream derivative, central differences, boundary VJP chaining and repeated
calls. The pure C test checks displacement, single-state Jacobian and multistate
Jacobian objective sensitivities against independently resolved central
differences. A separate C process checks dynamic loading without linking
LibTorch or the kernel in its own build.
