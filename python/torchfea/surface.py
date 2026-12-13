"""Named surfaces select zero-based rows and faces within each element block."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from ._ffi import call, indices
from .component import Component, ComponentDefinition, EmptyParameters, Runtime


@dataclass
class SurfaceParameters(EmptyParameters):
    pass


@dataclass
class SurfaceDefinition(ComponentDefinition):
    """Each group stores an element name, local rows and a zero-based face number."""

    groups: list[tuple[str, torch.Tensor, int]] = field(default_factory=list)
    parameters: SurfaceParameters = field(default_factory=SurfaceParameters)

    def __post_init__(self):
        groups = self.groups
        self.groups = []
        for block, rows, face in groups:
            self.add_group(block, rows, face)

    def add_group(
        self,
        element_name: str,
        element_indices: Sequence[int] | torch.Tensor,
        face: int,
    ) -> None:
        rows = indices(element_indices)
        if (
            not element_name
            or rows.ndim != 1
            or not rows.numel()
            or rows.min() < 0
            or face < 0
        ):
            raise ValueError(
                "Expected a named block, nonempty local rows and a zero-based face"
            )
        self.groups.append((element_name, rows.clone(), face))

    def _native(self):
        handle = call("create_SurfaceDefinition")
        for block, rows, face in self.groups:
            data = indices(rows)
            call("SurfaceDefinition_add_group", handle, block, data, data.numel(), face)
        return handle

    @classmethod
    def _read(cls, handle):
        surface = cls()
        for i in range(call("SurfaceDefinition_get_group_count", handle)):
            surface.add_group(
                call("SurfaceDefinition_get_element_name", handle, i),
                call("SurfaceDefinition_get_indices", handle, i),
                call("SurfaceDefinition_get_face", handle, i),
            )
        return surface


class SurfaceRuntime(Runtime):
    """Device tensors grouped by face interpolation type."""

    def get_triangle_mesh(self) -> torch.Tensor:
        """Part-local triangle indices [triangle, 3] including midside nodes."""
        return call("SurfaceRuntime_get_triangle_mesh", self._handle)

    def get_group_count(self) -> int:
        return call("SurfaceRuntime_get_group_count", self._handle)

    def get_connectivity(self, index: int = 0) -> torch.Tensor:
        return call("SurfaceRuntime_get_connectivity", self._handle, index)

    def get_normals(self, index: int = 0) -> torch.Tensor:
        return call("SurfaceRuntime_get_normals", self._handle, index)

    def get_points(self, index: int = 0) -> torch.Tensor:
        return call("SurfaceRuntime_get_points", self._handle, index)

    def get_weights(self, index: int = 0) -> torch.Tensor:
        return call("SurfaceRuntime_get_weights", self._handle, index)

    def get_jacobian(self, index: int = 0) -> torch.Tensor:
        return call("SurfaceRuntime_get_jacobian", self._handle, index)

    def get_det_jacobian(self, index: int = 0) -> torch.Tensor:
        return call("SurfaceRuntime_get_det_jacobian", self._handle, index)


class Surface(Component):
    Definition = SurfaceDefinition
    Parameters = SurfaceParameters
    Runtime = SurfaceRuntime
    _lookup = "get_surface"

    def get_triangle_mesh(self) -> torch.Tensor:
        """Part-local triangle indices [triangle, 3] including midside nodes."""
        return call("Surface_get_triangle_mesh", self._handle)
