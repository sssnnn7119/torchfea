"""Single-part CAD and closed triangle boundaries. Gmsh is loaded only on replay."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, fields, replace
from importlib import metadata
from pathlib import Path
from typing import TypeVar

import torch

from ._ffi import call, indices, names
from .materials import MaterialDefinition
from .part import PartDefinition


def _prepare_gmsh():
    if os.getenv("TORCHFEA_GMSH_LIBRARY") or os.getenv("GMSH_ROOT"):
        return
    filename = {"win32": "gmsh-4.15.dll", "darwin": "libgmsh.4.15.dylib"}.get(
        sys.platform, "libgmsh.so.4.15"
    )
    try:
        files = metadata.distribution("gmsh").files or ()
    except metadata.PackageNotFoundError:
        files = ()
    paths = [Path(file.locate()) for file in files if file.name == filename]
    paths.extend(
        Path(sys.prefix) / folder / filename
        for folder in ("lib", "Library/bin", "bin", "")
    )
    for path in paths:
        if path.is_file():
            call("GmshSession_set_library", path.resolve())
            return


@dataclass
class TriangleMesh:
    """Zero-based triangle shell. Preview results also carry a Gmsh tag per face."""

    nodes: torch.Tensor
    triangles: torch.Tensor
    surface_tags: torch.Tensor | None = None


class MeshData:
    """A detached tetrahedral mesh. Material regions use local C3D4 rows."""

    def __init__(self, handle):
        self._handle = handle
        part = self.to_part()
        self.nodes = part.parameters.nodes
        self.connectivity = part.get_element("C3D4").elems
        self.node_sets = part.node_sets
        self.surfaces = part.surfaces
        self.element_sets = {
            name: call("MeshData_get_element_set", handle, name)
            for name in names(handle, "MeshData_get_element_set")
        }

    def to_part(
        self, order: int = 1, *, material: MaterialDefinition | None = None
    ) -> PartDefinition:
        """Copy the native mesh to a fresh definition, optionally assigning one material."""
        return _part(self._handle, order, material)


def _part(handle, order, material):
    part = PartDefinition._read(call("MeshData_to_part", handle, order))
    if material is not None:
        part.get_element("C3D4").add_material(material)
    return part


class CADBoundary:
    """One closed exterior and zero or more disjoint closed holes."""

    def __init__(self):
        self._handle = call("create_CADBoundary")

    def set_exterior(self, mesh: TriangleMesh, name: str | None = None) -> None:
        call(
            "CADBoundary_set_exterior",
            self._handle,
            torch.as_tensor(mesh.nodes, dtype=torch.float64),
            indices(mesh.triangles),
            name,
        )

    def add_cavity(self, mesh: TriangleMesh, name: str | None = None) -> str:
        return call(
            "CADBoundary_add_cavity",
            self._handle,
            torch.as_tensor(mesh.nodes, dtype=torch.float64),
            indices(mesh.triangles),
            name,
        )

    def _mesh(self, mesh_size):
        _prepare_gmsh()
        return call("CADBoundary_mesh_data", self._handle, mesh_size)

    def mesh_data(self, mesh_size: float) -> MeshData:
        return MeshData(self._mesh(mesh_size))

    def mesh(
        self,
        mesh_size: float,
        *,
        order: int = 1,
        material: MaterialDefinition | None = None,
    ) -> PartDefinition:
        return _part(self._mesh(mesh_size), order, material)


@dataclass
class CADSetDefinition:
    kind: str
    selector: str
    name: str


@dataclass
class CADOperation:
    id: str = field(init=False, default="")

    def _record(self):
        values = []
        inputs = []
        for item in fields(self):
            if item.name in ("id", "step"):
                continue
            value = getattr(self, item.name)
            if item.name.endswith("_id"):
                inputs.append(value)
            else:
                values.append(float(value))
        return {
            "type": type(self).__name__,
            "id": self.id,
            "values": values,
            "inputs": inputs,
            "step": getattr(self, "step", ""),
        }


_Feature = TypeVar("_Feature", bound=CADOperation)


@dataclass
class StepImport(CADOperation):
    step: str


@dataclass
class Box(CADOperation):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    dx: float = 20.0
    dy: float = 10.0
    dz: float = 5.0


@dataclass
class Wedge(CADOperation):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    dx: float = 20.0
    dy: float = 10.0
    dz: float = 5.0
    ltx: float = 0.0


@dataclass
class Cylinder(CADOperation):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 20.0
    radius: float = 5.0


@dataclass
class Sphere(CADOperation):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    radius: float = 5.0


@dataclass
class Cone(CADOperation):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 20.0
    radius1: float = 5.0
    radius2: float = 1.0


@dataclass
class Torus(CADOperation):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    major_radius: float = 8.0
    minor_radius: float = 2.0


@dataclass
class Fuse(CADOperation):
    object_id: str
    tool_id: str


@dataclass
class Cut(CADOperation):
    object_id: str
    tool_id: str


@dataclass
class Intersect(CADOperation):
    object_id: str
    tool_id: str


@dataclass
class Fragment(CADOperation):
    object_id: str
    tool_id: str


@dataclass
class Translate(CADOperation):
    input_id: str
    dx: float = 5.0
    dy: float = 0.0
    dz: float = 0.0


@dataclass
class Rotate(CADOperation):
    input_id: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    az: float = 1.0
    angle: float = 1.5707963267948966


@dataclass
class Dilate(CADOperation):
    input_id: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    sz: float = 1.0


@dataclass
class Mirror(CADOperation):
    input_id: str
    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 0.0


_OPERATIONS = {
    cls.__name__: cls
    for cls in (
        StepImport,
        Box,
        Wedge,
        Cylinder,
        Sphere,
        Cone,
        Torus,
        Fuse,
        Cut,
        Intersect,
        Fragment,
        Translate,
        Rotate,
        Dilate,
        Mirror,
    )
}


@dataclass
class CADHistory:
    """Ordered OCC features replayed as one part. Transform angles are in radians."""

    mesh_size: float = 1.0
    exterior_surface: str = "extern"
    operations: list[CADOperation] = field(default_factory=list, init=False)
    sets: list[CADSetDefinition] = field(default_factory=list, init=False)

    def add_operation(self, operation: _Feature, name: str | None = None) -> _Feature:
        used = {op.id for op in self.operations}
        if name is None:
            index = 1
            while (name := f"{type(operation).__name__}-{index}") in used:
                index += 1
        if not name or name in used:
            raise ValueError(f"Invalid or duplicate CAD operation name: {name!r}")
        result = replace(operation)
        result.id = name
        self.operations.append(result)
        return result

    def import_step(
        self, path: str | os.PathLike[str], name: str | None = None
    ) -> StepImport:
        return self.add_operation(
            StepImport(Path(path).read_bytes().decode("utf-8")), name
        )

    def _add_set(self, kind, selector, name):
        if selector == "all":
            selector = "cad:all"
        elif isinstance(selector, int):
            entity = {"surface": "surface", "element": "volume", "node": "vertex"}[kind]
            selector = f"cad:{entity}:{selector}"
        used = {s.name for s in self.sets if s.kind == kind}
        if name is None:
            index = 0
            while (name := f"{kind.capitalize()}Set_{index}") in used:
                index += 1
        if not name or name in used:
            raise ValueError(f"Invalid or duplicate CAD {kind} selection: {name!r}")
        selection = CADSetDefinition(kind, selector, name)
        self.sets.append(selection)
        return selection

    def add_node_set(
        self, selector: str | int, name: str | None = None
    ) -> CADSetDefinition:
        return self._add_set("node", selector, name)

    def add_element_set(
        self, selector: str | int, name: str | None = None
    ) -> CADSetDefinition:
        return self._add_set("element", selector, name)

    def add_surface_set(
        self, selector: str | int, name: str | None = None
    ) -> CADSetDefinition:
        return self._add_set("surface", selector, name)

    def add_box(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        dx: float = 20.0,
        dy: float = 10.0,
        dz: float = 5.0,
        name: str | None = None,
    ) -> Box:
        return self.add_operation(Box(x, y, z, dx, dy, dz), name)

    def add_wedge(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        dx: float = 20.0,
        dy: float = 10.0,
        dz: float = 5.0,
        ltx: float = 0.0,
        name: str | None = None,
    ) -> Wedge:
        return self.add_operation(Wedge(x, y, z, dx, dy, dz, ltx), name)

    def add_cylinder(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 20.0,
        radius: float = 5.0,
        name: str | None = None,
    ) -> Cylinder:
        return self.add_operation(Cylinder(x, y, z, dx, dy, dz, radius), name)

    def add_sphere(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        radius: float = 5.0,
        name: str | None = None,
    ) -> Sphere:
        return self.add_operation(Sphere(x, y, z, radius), name)

    def add_cone(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 20.0,
        radius1: float = 5.0,
        radius2: float = 1.0,
        name: str | None = None,
    ) -> Cone:
        return self.add_operation(Cone(x, y, z, dx, dy, dz, radius1, radius2), name)

    def add_torus(
        self,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        major_radius: float = 8.0,
        minor_radius: float = 2.0,
        name: str | None = None,
    ) -> Torus:
        return self.add_operation(Torus(x, y, z, major_radius, minor_radius), name)

    def fuse(self, object_id: str, tool_id: str, name: str | None = None) -> Fuse:
        return self.add_operation(Fuse(object_id, tool_id), name)

    def cut(self, object_id: str, tool_id: str, name: str | None = None) -> Cut:
        return self.add_operation(Cut(object_id, tool_id), name)

    def intersect(
        self, object_id: str, tool_id: str, name: str | None = None
    ) -> Intersect:
        return self.add_operation(Intersect(object_id, tool_id), name)

    def fragment(
        self, object_id: str, tool_id: str, name: str | None = None
    ) -> Fragment:
        return self.add_operation(Fragment(object_id, tool_id), name)

    def translate(
        self,
        input_id: str,
        dx: float = 5.0,
        dy: float = 0.0,
        dz: float = 0.0,
        name: str | None = None,
    ) -> Translate:
        return self.add_operation(Translate(input_id, dx, dy, dz), name)

    def rotate(
        self,
        input_id: str,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        ax: float = 0.0,
        ay: float = 0.0,
        az: float = 1.0,
        angle: float = 1.5707963267948966,
        name: str | None = None,
    ) -> Rotate:
        return self.add_operation(Rotate(input_id, x, y, z, ax, ay, az, angle), name)

    def dilate(
        self,
        input_id: str,
        x: float = 0.0,
        y: float = 0.0,
        z: float = 0.0,
        sx: float = 1.0,
        sy: float = 1.0,
        sz: float = 1.0,
        name: str | None = None,
    ) -> Dilate:
        return self.add_operation(Dilate(input_id, x, y, z, sx, sy, sz), name)

    def mirror(
        self,
        input_id: str,
        a: float = 1.0,
        b: float = 0.0,
        c: float = 0.0,
        d: float = 0.0,
        name: str | None = None,
    ) -> Mirror:
        return self.add_operation(Mirror(input_id, a, b, c, d), name)

    def _native(self, mesh_size=None):
        doc = {
            "version": 1,
            "mesh_size": float(self.mesh_size if mesh_size is None else mesh_size),
            "exterior_surface": self.exterior_surface,
            "operations": [op._record() for op in self.operations],
            "sets": [vars(s) for s in self.sets],
        }
        return call("create_CADHistory", json.dumps(doc, allow_nan=False))

    def save(self, path: str | os.PathLike[str]) -> None:
        call("CADHistory_save", self._native(), path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> CADHistory:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        call("create_CADHistory", json.dumps(doc))
        history = cls(doc["mesh_size"], doc["exterior_surface"])
        for op in doc["operations"]:
            feature = _OPERATIONS[op["type"]]
            args = (
                [op["step"]] if feature is StepImport else op["inputs"] + op["values"]
            )
            history.add_operation(feature(*args), op["id"])
        for selection in doc["sets"]:
            history._add_set(**selection)
        return history

    def export_step(self, path: str | os.PathLike[str]) -> None:
        _prepare_gmsh()
        call("CADHistory_export_step", self._native(), path)

    def preview(self) -> TriangleMesh:
        _prepare_gmsh()
        return TriangleMesh(*call("CADHistory_preview", self._native()))

    def _mesh(self, mesh_size):
        _prepare_gmsh()
        return call("CADHistory_mesh_data", self._native(mesh_size))

    def mesh_data(self, mesh_size: float | None = None) -> MeshData:
        return MeshData(self._mesh(mesh_size))

    def mesh(
        self,
        mesh_size: float | None = None,
        *,
        order: int = 1,
        material: MaterialDefinition | None = None,
    ) -> PartDefinition:
        return _part(self._mesh(mesh_size), order, material)
