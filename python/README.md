# Python facade using ctypes

`python/torchfea` loads the shared C API library with `ctypes.CDLL`. It provides
the model classes, options, solving, persistence, sparse operations and ordinary,
single-state Jacobian and multistate Jacobian sensitivity callbacks. Tensor
arguments and results are regular `torch.Tensor` objects.

Build a development package with the active PyTorch environment:

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DTORCHFEA_BUILD_PYTHON=ON
cmake --build build/native --target torchfea_python
PYTHONPATH=build/native/python python example/python/pressure_test.py \
    example/models/C3D4.inp build/result.npz build/sensitivity.csv cpu
```

The Python target copies the `.py` files and C API shared library into
`build/native/python/torchfea`. It can be built with `TORCHFEA_BUILD_CPP=OFF`.
It requires no Python development headers or compiled Python extension.

The package includes generated `.pyi` declarations and a `py.typed` marker for
editor completion of constructors, method arguments, typed properties, options
and sensitivity callbacks. Regenerate the declarations with
`python cpp/generate_bindings.py` after changing the C API. The repository's
VS Code settings add `python/` to the analysis search path; select the Python
interpreter containing PyTorch to resolve its Tensor types.

To install from the repository root, first install PyTorch 2.9.1 in the active
environment with the CPU or CUDA variant you need. Then run:

```sh
python -m pip install "setuptools>=64" wheel "cmake>=3.20"
python -m pip install --no-build-isolation .
```

For an editable development installation in that same environment:

```sh
python -m pip install --no-build-isolation -e .
python -c "import torchfea as fe; print(fe.load_library()._name)"
```

Editable installation builds the C API library next to `python/torchfea`'s
Python files, including `torchfea.dll` on Windows. Python edits take effect
immediately; rerun the installation after changing C++ sources. Both default
and strict editable modes are supported.

The platform wheel contains the ctypes sources and native C API runtime.
PyTorch 2.9.1 supplies LibTorch; the CPU/CUDA build is selected by the user's
PyTorch installation. Use the matching PyTorch installation when building
and running the package. `--no-build-isolation` builds against that environment's
Torch. `CMAKE_ARGS` passes additional CMake configuration arguments, and
`CMAKE_BUILD_PARALLEL_LEVEL` controls the native build parallelism.
`TORCHFEA_BUILD_DIRECTORY` can select an existing CMake build directory to reuse
compiled objects from the same Python and Torch environment.

For an existing C API build, the source package can also be used directly:

```sh
PYTHONPATH=python TORCHFEA_LIBRARY=/path/to/libtorchfea.so python your_analysis.py
```

Library discovery checks `TORCHFEA_LIBRARY`, the package directory, checkout
build directories and the system loader. Alternatively, call
`torchfea.load_library(path)` before constructing objects. All C function
signatures and option layouts come from `include/torchfea.h`.

```python
import torch
import torchfea as fe

fe.set_default_dtype(torch.float64)
deck = fe.FeaInp()
deck.read_inp("example/models/C3D4.inp")
controller = deck.to_controller()
assembly = controller.assembly
options = fe.StaticOptions()
options.m_tol_error = 1e-8
solver = fe.StaticImplicitSolver(options)
controller.solver = solver
```

See the complete pressure and coordinate sensitivity case in
[`example/python/pressure_test.py`](../example/python/pressure_test.py). Its
model, parameters and CSV columns match the kernel, C and C++ facade examples.

Getters expose live Tensors and the most specific known model wrapper. Named
registry getters retain their own C handles. `close()` and context managers
release a Python reference without removing registered native objects. Errors
raise `torchfea.Error` with the original C status in `m_status`. Exceptions from
apply/objective callbacks retain their original Python type and traceback.

Model inspection and postprocessing use public queries:

```python
assembly = controller.assembly
instance = assembly.get_instance("final_model")
part = instance.part  # Requires assembly initialization; retains the native part.
names = [part.get_element_name(index) for index in range(part.element_count)]
node_sets = [part.get_node_set_name(index) for index in range(part.node_set_count)]
element_sets = [part.get_element_set_name(index) for index in range(part.element_set_count)]
surface_sets = [part.get_surface_set_name(index) for index in range(part.surface_set_count)]

blocks = assembly.gc_to_rgc(result.gc)
rotation = instance.rotation_matrix  # Identity matrix for a zero rotation.
local_displacement = blocks[instance.rgc_index] @ rotation
element = part.get_element(names[0])  # Concrete C3D* object, also an Element3D.
labels, connectivity = element.element_labels, element.connectivity
points = element.get_gaussian_points(instance.nodes)  # Global positions [G, E, 3].
weights = element.gaussian_weights                    # Reference volumes [G, E].
energy = element.get_strain_energy_density(local_displacement)
deformation = element.get_deformation_gradient(local_displacement)
piola = element.get_first_piola_stress(local_displacement)
stress_local = element.get_cauchy_stress(local_displacement)
stress_global = rotation @ stress_local @ rotation.T
```

Part names enumerate registration order. `part.exterior_surface` is writable;
`instance.part_name`, `translation` and `rotation` expose the placement, and
`instance.enabled` preserves `True`, `False` and `None`. Connectivity, element
labels and pose Tensors are independent snapshots. Geometry and physical-field
results retain their autograd history. Reinitialize the part after changing
its reference nodes. Full layouts, coordinate frames and C contracts are
documented in [`docs/C_API.md`](../docs/C_API.md#mesh-inspection-and-integration-point-results).

The Tensor bridge retains PyTorch's TensorImpl capsule through two opaque C API
functions. It preserves storage, views and upstream autograd history. This
requires PyTorch's `_tensor_impl_raw_handle` and `_wrap_tensor_impl` hooks and
the same LibTorch runtime as the C library; capability checks report unsupported
PyTorch builds. These runtime hooks are exercised with PyTorch 2.9.1 by the
binding tests.

Numeric scalar and component-array constructors follow the C API's host-value
contract. For differentiable load parameters, assign a live Tensor through
`load.parameters` after constructing the load. Tensor-valued material and
geometry inputs can be passed directly.

For an objective constructed in Python from a solved state and an upstream
non-leaf parameter, use the equilibrium VJP:

```python
# x is a caller leaf, and d = 1 + x.square() has been assigned as a model parameter.
result = controller.solve()
u = result.prepare_autograd()
loss = u.square().sum() + d
gradient, = solver.get_vjp(result, loss, [x])
```

`get_vjp` supports first derivatives. `get_sensitivity` creates a local design
leaf, calls `apply(assembly, design)` and `objective(result, assembly)`, and
returns a detached gradient with the design shape. Multistate Jacobian
objectives receive an ordered list of results. To propagate a detached design
gradient further upstream, use it as the seed in `torch.autograd.grad`.

On Windows/Linux x86_64, the package also installs the MKL runtime for PARDISO.
The Python loader locates its DLL/shared library from the active installation's
package records or prefix; pip, uv, Conda and user-site installs are supported.
Use `fe.set_default_dtype(torch.float64)` before constructing an FEA model.
`fe.SparseSolver.pardiso_diagnostic()` reports the runtime path or loading errors;
a factorized solver's `backend` property reports the actual selected backend.
An explicit `PYPARDISO_MKL_RT` overrides discovery and is never silently replaced.
PARDISO uses MKL's TBB threading layer by default to retain parallel factorization
without loading a second Intel OpenMP runtime alongside PyTorch. An explicit
`MKL_THREADING_LAYER` set before starting Python is respected; the selected layer
appears in `pardiso_diagnostic()`.
