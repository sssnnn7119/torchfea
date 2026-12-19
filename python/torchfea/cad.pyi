import os
from dataclasses import dataclass
from typing import TypeVar

import torch

from .materials import MaterialDefinition
from .part import PartDefinition
from .surface import SurfaceDefinition

@dataclass
class TriangleMesh:
    """Zero-based triangle shell. Preview results also carry a Gmsh tag per face."""

    nodes: torch.Tensor
    triangles: torch.Tensor
    surface_tags: torch.Tensor | None = None

class MeshData:
    nodes: torch.Tensor
    connectivity: torch.Tensor
    node_sets: dict[str, torch.Tensor]
    element_sets: dict[str, torch.Tensor]
    surfaces: dict[str, SurfaceDefinition]

    def __init__(self, handle) -> None: ...
    def to_part(
        self, order: int = ..., *, material: MaterialDefinition | None = ...
    ) -> PartDefinition: ...

class CADBoundary:
    """One closed exterior and zero or more disjoint closed holes."""

    def __init__(self) -> None: ...
    def set_exterior(self, mesh: TriangleMesh, name: str | None = ...) -> None: ...
    def add_cavity(self, mesh: TriangleMesh, name: str | None = ...) -> str: ...
    def mesh_data(self, mesh_size: float) -> MeshData: ...
    def mesh(
        self,
        mesh_size: float,
        *,
        order: int = ...,
        material: MaterialDefinition | None = ...,
    ) -> PartDefinition: ...

@dataclass
class CADSetDefinition:
    kind: str
    selector: str
    name: str

class CADOperation:
    id: str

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

class CADHistory:
    """Ordered OCC features replayed as one part. Transform angles are in radians."""

    mesh_size: float
    exterior_surface: str
    operations: list[CADOperation]
    sets: list[CADSetDefinition]

    def __init__(self, mesh_size: float = ..., exterior_surface: str = ...) -> None: ...
    def add_operation(
        self, operation: _Feature, name: str | None = ...
    ) -> _Feature: ...
    def import_step(
        self, path: str | os.PathLike[str], name: str | None = ...
    ) -> StepImport: ...
    def add_node_set(
        self, selector: str | int, name: str | None = ...
    ) -> CADSetDefinition: ...
    def add_element_set(
        self, selector: str | int, name: str | None = ...
    ) -> CADSetDefinition: ...
    def add_surface_set(
        self, selector: str | int, name: str | None = ...
    ) -> CADSetDefinition: ...
    def add_box(
        self,
        x: float = ...,
        y: float = ...,
        z: float = ...,
        dx: float = ...,
        dy: float = ...,
        dz: float = ...,
        name: str | None = ...,
    ) -> Box: ...
    def add_wedge(
        self,
        x: float = ...,
        y: float = ...,
        z: float = ...,
        dx: float = ...,
        dy: float = ...,
        dz: float = ...,
        ltx: float = ...,
        name: str | None = ...,
    ) -> Wedge: ...
    def add_cylinder(
        self,
        x: float = ...,
        y: float = ...,
        z: float = ...,
        dx: float = ...,
        dy: float = ...,
        dz: float = ...,
        radius: float = ...,
        name: str | None = ...,
    ) -> Cylinder: ...
    def add_sphere(
        self,
        x: float = ...,
        y: float = ...,
        z: float = ...,
        radius: float = ...,
        name: str | None = ...,
    ) -> Sphere: ...
    def add_cone(
        self,
        x: float = ...,
        y: float = ...,
        z: float = ...,
        dx: float = ...,
        dy: float = ...,
        dz: float = ...,
        radius1: float = ...,
        radius2: float = ...,
        name: str | None = ...,
    ) -> Cone: ...
    def add_torus(
        self,
        x: float = ...,
        y: float = ...,
        z: float = ...,
        major_radius: float = ...,
        minor_radius: float = ...,
        name: str | None = ...,
    ) -> Torus: ...
    def fuse(self, object_id: str, tool_id: str, name: str | None = ...) -> Fuse: ...
    def cut(self, object_id: str, tool_id: str, name: str | None = ...) -> Cut: ...
    def intersect(
        self, object_id: str, tool_id: str, name: str | None = ...
    ) -> Intersect: ...
    def fragment(
        self, object_id: str, tool_id: str, name: str | None = ...
    ) -> Fragment: ...
    def translate(
        self,
        input_id: str,
        dx: float = ...,
        dy: float = ...,
        dz: float = ...,
        name: str | None = ...,
    ) -> Translate: ...
    def rotate(
        self,
        input_id: str,
        x: float = ...,
        y: float = ...,
        z: float = ...,
        ax: float = ...,
        ay: float = ...,
        az: float = ...,
        angle: float = ...,
        name: str | None = ...,
    ) -> Rotate: ...
    def dilate(
        self,
        input_id: str,
        x: float = ...,
        y: float = ...,
        z: float = ...,
        sx: float = ...,
        sy: float = ...,
        sz: float = ...,
        name: str | None = ...,
    ) -> Dilate: ...
    def mirror(
        self,
        input_id: str,
        a: float = ...,
        b: float = ...,
        c: float = ...,
        d: float = ...,
        name: str | None = ...,
    ) -> Mirror: ...
    def save(self, path: str | os.PathLike[str]) -> None: ...
    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> CADHistory: ...
    def export_step(self, path: str | os.PathLike[str]) -> None: ...
    def preview(self) -> TriangleMesh: ...
    def mesh_data(self, mesh_size: float | None = ...) -> MeshData: ...
    def mesh(
        self,
        mesh_size: float | None = ...,
        *,
        order: int = ...,
        material: MaterialDefinition | None = ...,
    ) -> PartDefinition: ...
