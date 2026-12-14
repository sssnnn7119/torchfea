"""Part topology, editable reference coordinates and prepared geometry."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import torch

from ._ffi import call, indices, names
from .component import (
    ComponentDefinition,
    ComponentParameters,
    _add,
    _ParameterizedComponent,
)
from .elements import Element3D, ElementDefinition, _elements
from .surface import Surface, SurfaceDefinition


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

    def delete_element(self, name: str) -> None:
        """Remove a block from future builds."""
        del self.elements[name]

    def add_node_set(
        self, node_indices: Sequence[int] | torch.Tensor, name: str | None = None
    ) -> str:
        """Add zero-based node indices and return the explicit or generated NodeSet_N name."""
        rows = indices(node_indices, copy=True)
        return _add(self.node_sets, rows, name, torch.Tensor, prefix="NodeSet")

    def get_node_set(self, name: str) -> torch.Tensor:
        """Copy the original node selection before any order promotion."""
        return self.node_sets[name].clone()

    def delete_node_set(self, name: str) -> None:
        """Remove a named selection from future builds."""
        del self.node_sets[name]

    def add_surface(self, surface: SurfaceDefinition, name: str | None = None) -> str:
        if name == "part_extern":
            raise ValueError(
                "Surface name part_extern is reserved for the part exterior."
            )
        return _add(self.surfaces, surface, name, SurfaceDefinition)

    def get_surface(self, name: str) -> SurfaceDefinition:
        return self.surfaces[name]

    def delete_surface(self, name: str) -> None:
        """Remove a named surface from future builds."""
        del self.surfaces[name]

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
            PartParameters._from_native((call("PartDefinition_get_nodes", handle),)),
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


class Part(_ParameterizedComponent):
    Definition = PartDefinition
    Parameters = PartParameters

    def get_node_count(self) -> int:
        """Count reference nodes including generated midside nodes."""
        return call("Part_get_node_count", self._handle)

    def get_node_set(self, name: str) -> torch.Tensor:
        """Copy a resolved selection including any generated midside nodes."""
        return call("Part_get_node_set", self._handle, name)

    def get_node_sets(self) -> dict[str, torch.Tensor]:
        """Copy all node sets in part-local numbering."""
        return {
            name: self.get_node_set(name)
            for name in names(self._handle, "Part_get_node_set")
        }

    def get_surface_connectivity(self, name: str) -> tuple[tuple[int, ...], ...]:
        """Return mixed-width face rows in the original selection order."""
        offsets, nodes = call("Part_get_surface_connectivity", self._handle, name)
        bounds = offsets.tolist()
        values = nodes.tolist()
        return tuple(tuple(values[i:j]) for i, j in pairwise(bounds))

    def get_reference_nodes(self) -> torch.Tensor:
        """Return reference nodes including generated midside coordinates."""
        return call("Part_get_reference_nodes", self._handle)

    def get_nodes(self) -> torch.Tensor:
        return call("Part_get_nodes", self._handle)

    @property
    def nodes(self) -> torch.Tensor:
        return self.get_nodes()

    def get_parameters(self) -> PartParameters:
        return PartParameters._from_native((self.get_nodes(),))

    def set_parameters(self, parameters: PartParameters) -> None:
        """Update source coordinates. A different node count requires a new Assembly."""
        self._validate(parameters)
        call("Part_set_parameters", self._handle, parameters.nodes)

    def get_element(self, name: str) -> Element3D:
        handle = self._borrow("Part", "element", name)
        block = self._definition.elements[name]
        if self._definition.order > 1:
            block = ElementDefinition._read(call("Element3D_get_definition", handle))
        model = _elements[type(block).__name__.removesuffix("Definition")]
        return model(handle, block, self, name)

    def get_surface(self, name: str) -> Surface:
        handle = self._borrow("Part", "surface", name)
        definition = self._definition.surfaces.get(name)
        if definition is None:
            definition = SurfaceDefinition._read(call("Surface_get_definition", handle))
        return Surface(handle, definition, self, name)
