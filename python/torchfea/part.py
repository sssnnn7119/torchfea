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
    element_sets: dict[str, torch.Tensor] = field(default_factory=dict)
    surfaces: dict[str, list[tuple[torch.Tensor, int]]] = field(default_factory=dict)

    def add_element(self, element: ElementDefinition, name: str | None = None) -> str:
        return _add(self.elements, element, name, ElementDefinition)

    def get_element(self, name: str) -> ElementDefinition:
        return self.elements[name]

    def add_node_set(
        self, name: str, node_indices: Sequence[int] | torch.Tensor
    ) -> None:
        self.node_sets[name] = indices(node_indices).clone()

    def add_element_set(
        self, name: str, element_labels: Sequence[int] | torch.Tensor
    ) -> None:
        self.element_sets[name] = indices(element_labels).clone()

    def add_surface(
        self, name: str, element_labels: Sequence[int] | torch.Tensor, face: int
    ) -> None:
        """Append a group of faces. S1 is zero, S2 is one."""
        self.surfaces.setdefault(name, []).append(
            (indices(element_labels).clone(), face)
        )

    def add_surface_set(
        self, name: str, elements: Sequence[tuple[Sequence[int] | torch.Tensor, int]]
    ) -> None:
        self.surfaces[name] = [
            (indices(labels).clone(), face) for labels, face in elements
        ]

    def _native(self):
        part = call("create_PartDefinition", self.parameters.nodes, self.order)
        for name, block in self.elements.items():
            call("PartDefinition_set_element", part, name, block._native())
        for kind, groups in [
            ("node_set", self.node_sets),
            ("element_set", self.element_sets),
        ]:
            for name, values in groups.items():
                data = indices(values)
                call("PartDefinition_set_" + kind, part, name, data, data.numel())
        for name, groups in self.surfaces.items():
            if not groups:
                raise ValueError(f"Surface {name!r} has no faces")
            for labels, face in groups:
                data = indices(labels)
                call("PartDefinition_add_surface", part, name, data, data.numel(), face)
        return part

    @classmethod
    def _read(cls, handle):
        part = cls(
            PartParameters(call("PartDefinition_get_nodes", handle)),
            call("PartDefinition_get_order", handle),
        )
        for name in names(handle, "PartDefinition_get_element"):
            part.elements[name] = ElementDefinition._read(
                call("PartDefinition_get_element", handle, name)
            )
        for kind, groups in [
            ("node_set", part.node_sets),
            ("element_set", part.element_sets),
        ]:
            for name in names(handle, "PartDefinition_get_" + kind):
                groups[name] = call("PartDefinition_get_" + kind, handle, name)
        for name in names(handle, "PartDefinition_get_surface"):
            count = call("PartDefinition_get_surface_group_count", handle, name)
            part.surfaces[name] = [
                (
                    call("PartDefinition_get_surface_labels", handle, name, i),
                    call("PartDefinition_get_surface_face", handle, name, i),
                )
                for i in range(count)
            ]
        return part


class PartRuntime(Runtime):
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
