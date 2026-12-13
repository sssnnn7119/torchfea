"""Part topology, editable reference coordinates and prepared geometry."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from ._ffi import call, indices, names
from .component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    Runtime,
    _add,
)
from .surface import Surface, SurfaceDefinition, SurfaceRuntime
from .elements import Element3D, Element3DRuntime, ElementDefinition, _model


@dataclass
class PartParameters(ComponentParameters):
    nodes: torch.Tensor


@dataclass
class PartDefinition(ComponentDefinition):
    """Mesh inputs. Face numbers and local node indices start at zero."""

    parameters: PartParameters
    order: int = 1
    elements: dict[str, ElementDefinition] = field(default_factory=dict)
    node_sets: dict[str, torch.Tensor] = field(default_factory=dict)
    surfaces: dict[str, SurfaceDefinition] = field(default_factory=dict)

    def add_element(self, element: ElementDefinition, name: str | None = None) -> str:
        return _add(self.elements, element, name, ElementDefinition)

    def get_element(self, name: str) -> ElementDefinition:
        return self.elements[name]

    def add_node_set(
        self, node_indices: Sequence[int] | torch.Tensor, name: str | None = None
    ) -> str:
        """Add zero-based node indices and return the explicit or generated NodeSet_N name."""
        rows = indices(node_indices).clone()
        return _add(self.node_sets, rows, name, torch.Tensor, prefix="NodeSet")

    def add_surface(self, surface: SurfaceDefinition, name: str | None = None) -> str:
        if name == "part_extern":
            raise ValueError("Surface name part_extern is reserved for the part exterior.")
        return _add(self.surfaces, surface, name, SurfaceDefinition)

    def get_surface(self, name: str) -> SurfaceDefinition:
        return self.surfaces[name]

    def _native(self):
        part = call("create_PartDefinition", self.parameters.nodes, self.order)
        for name, block in self.elements.items():
            if not block.materials and not block.energies:
                raise ValueError(
                    f"Element block {name!r} has no material or independent energy."
                )
            call("PartDefinition_set_element", part, name, block._native())
        for name, values in self.node_sets.items():
            data = indices(values)
            call("PartDefinition_set_node_set", part, name, data, data.numel())
        for name, surface in self.surfaces.items():
            if not surface.groups:
                raise ValueError(f"Surface {name!r} has no faces")
            call("PartDefinition_set_surface", part, name, surface._native())
        return part

    @classmethod
    def _read(cls, handle):
        part = cls(
            PartParameters(call("PartDefinition_get_nodes", handle)),
            call("PartDefinition_get_order", handle),
        )
        for name in names(handle, "PartDefinition_get_element"):
            part.add_element(
                ElementDefinition._read(
                    call("PartDefinition_get_element", handle, name)
                ),
                name,
            )
        for name in names(handle, "PartDefinition_get_node_set"):
            part.node_sets[name] = call("PartDefinition_get_node_set", handle, name)
        for name in names(handle, "PartDefinition_get_surface"):
            part.add_surface(
                SurfaceDefinition._read(
                    call("PartDefinition_get_surface", handle, name)
                ),
                name,
            )
        return part


class PartRuntime(Runtime):
    def get_surface(self, name: str) -> SurfaceRuntime:
        return SurfaceRuntime(
            call("PartRuntime_get_surface", self._handle, name),
            self._definition.surfaces.get(name),
            self.device,
        )

    def get_nodes(self) -> torch.Tensor:
        """Reference coordinates including any generated quadratic nodes."""
        return call("PartRuntime_get_nodes", self._handle)

    @property
    def nodes(self) -> torch.Tensor:
        return self.get_nodes()

    def get_element(self, name: str) -> Element3DRuntime:
        block = self._definition.elements[name]
        model = _model(block, self._definition.order)
        return model.Runtime(
            call("PartRuntime_get_element", self._handle, name), block, self.device
        )


class Part(Component):
    Definition = PartDefinition
    Parameters = PartParameters
    Runtime = PartRuntime
    _lookup = "get_part"

    def get_nodes(self) -> torch.Tensor:
        return call("Part_get_nodes", self._handle)

    @property
    def nodes(self) -> torch.Tensor:
        return self.get_nodes()

    def get_parameters(self) -> PartParameters:
        return PartParameters(self.get_nodes())

    def set_parameters(self, parameters: PartParameters) -> None:
        self._validate(parameters)
        call("Part_set_parameters", self._handle, parameters.nodes)

    def get_element(self, name: str) -> Element3D:
        handle = call("Part_get_element", self._handle, name)
        block = self._definition.elements[name]
        if self._definition.order > 1:
            block = ElementDefinition._read(call("Element3D_get_definition", handle))
        return _model(block, 1)(handle, block, self, name)

    def get_surface(self, name: str) -> Surface:
        handle = call("Part_get_surface", self._handle, name)
        definition = self._definition.surfaces.get(name)
        if definition is None:
            definition = SurfaceDefinition._read(call("Surface_get_definition", handle))
        return Surface(handle, definition, self, name)
