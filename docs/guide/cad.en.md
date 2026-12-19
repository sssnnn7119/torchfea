# Create one part from CAD or triangle shells

[中文](cad.md) · [Cantilever example](../../example/python/cantilever_beam.py)

The C++ module in `modules/cad` uses Gmsh's built-in OpenCASCADE geometry engine. It generates a single part containing one C3D4 block. Individual volumes are available as element sets for material assignment.

## Runtime requirements

Run `python -m pip install torchfea` or, from the repository root, `python -m pip install -e .`. Both install Gmsh 4.15 automatically on Linux x86-64, Windows x64 and macOS. Linux and Windows ARM64 lack matching [Gmsh wheels](https://pypi.org/project/gmsh/4.15.2/#files). For CAD on those platforms, provide an OCC-enabled Gmsh 4.15.x shared library for your architecture. Some Linux builds also require `libGLU.so.1`.

Set `TORCHFEA_GMSH_LIBRARY` to a full library path to override discovery. Otherwise, the Python binding looks for the installed Gmsh package unless `GMSH_ROOT` specifies an SDK. Native code also checks `CONDA_PREFIX` and the system loader paths. The usual filenames are `libgmsh.so.4.15`, `libgmsh.4.15.dylib` and `gmsh-4.15.dll`.

C++ consumers can link the CMake target with `target_link_libraries(app PRIVATE torchfea_cad)`. The C ABI is part of `torchfea_capi`. Neither requires Python or a standalone OCC installation. The first preview, STEP export or mesh generation loads Gmsh. CAD calls are serialized within the process. End any caller-owned Gmsh session before invoking these operations.

## Solid features

```python
import torchfea as fe

history = fe.cad.CADHistory(mesh_size=1.0)
beam = history.add_box(dx=20, dy=8, dz=4, name="beam")
hole = history.add_cylinder(x=10, y=4, z=-1, dz=6, radius=1.5)
history.cut(beam.id, hole.id)
history.add_surface_set("all", "skin")
history.save("beam.json")

part = history.mesh(order=2)
steel = fe.materials.LinearElasticDefinition(
    fe.materials.LinearElasticParameters(E=210000.0, nu=0.3)
)
part.get_element("C3D4").add_material(steel, "steel")
```

```cpp
#include "cad/history.h"

torchfea::cad::CADHistory history(1.0);
const auto beam = history.add_operation(torchfea::cad::Box(0, 0, 0, 20, 8, 4), "beam");
const auto hole = history.add_operation(torchfea::cad::Cylinder(10, 4, -1, 0, 0, 6, 1.5));
history.add_operation(torchfea::cad::Cut(beam, hole));
history.add_surface_set("all", "skin");
auto part = history.mesh(2);
```

Construct boxes, wedges, cylinders, spheres, cones and tori. Boolean operations (`fuse`, `cut`, `intersect`, `fragment`) and transforms (`translate`, `rotate`, `dilate`, `mirror`) consume their input IDs. Use the returned ID for the next operation. Angles are in radians. Use `fragment` to make a conforming interface.

`import_step(path)` embeds STEP text in the history. `export_step(path)` writes the final solids. `CADHistory.load(path)` reads this module's JSON format. It is independent of the previous standalone package's JSON and the solver's `.tfea` format. A saved FE model can be solved without its construction history or Gmsh.

## Selections and meshing

`preview()` returns a triangle mesh with one Gmsh surface tag per triangle in `surface_tags`. Check tags again after geometry edits. `mesh_data()` exposes coordinates, connectivity and element sets. Use `to_part(order=2)` on the result or call `history.mesh(order=2)` directly. Add materials to the linear block. TorchFEA creates the quadratic nodes during runtime construction.

| Method | Selectors | Output |
| --- | --- | --- |
| `add_node_set` | `cad:vertex:1`, `cad:curve:1`, `cad:surface:1`, `all` | Local node rows |
| `add_element_set` | `cad:volume:1`, `all` | Local C3D4 rows in `MeshData.element_sets` |
| `add_surface_set` | `cad:surface:1`, `all` | Surface and `surface_<name>_nodes` |

Gmsh tags are separate from zero-based mesh rows. `extern` includes all faces incident on a single tetrahedron, including cavity walls. Selecting an internal fragment interface explicitly includes both sides. The kernel reserves `part_extern` for its own exterior.

## Closed triangle boundaries

```python
outer = fe.cad.CADHistory(mesh_size=0.5)
outer.add_box(dx=2, dy=2, dz=2)
shell = outer.preview()
boundary = fe.cad.CADBoundary()
boundary.set_exterior(shell, "outer")
boundary.add_cavity(fe.cad.TriangleMesh(shell.nodes * 0.5 + 0.5, shell.triangles), "inner")
part = boundary.mesh(0.5)
```

Each shell has its own floating coordinates `[N,3]` and zero-based integer triangles `[T,3]`. Supply closed, non-self-intersecting surfaces. Cavities must be disjoint and fully inside the exterior. Gmsh retains the boundary triangulation and meshes the interior. Each shell produces a surface and a node set with the same name, defaulting to `surface_0_All`, `surface_1_All` and so on. Meshing is outside autograd. Build a sensitivity graph using the resulting part parameters.
