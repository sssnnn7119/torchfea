from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .._ffi import call, indices, names
from ..component import (
    ComponentDefinition,
    EmptyParameters,
    EnergyProvider,
    _ParameterizedComponent,
)
from ..materials import MaterialDefinition


@dataclass
class ElementParameters(EmptyParameters):
    pass


class ElementDefinition(ComponentDefinition):
    """Rows are local to this block. Materials without a region apply to every row."""

    def __init__(
        self,
        elems: torch.Tensor | Sequence[Sequence[int]],
        material: MaterialDefinition | None = None,
    ):
        self.elems = indices(elems, copy=True)
        self.materials: dict[str, MaterialDefinition] = {}
        self.material_element_indices: dict[str, torch.Tensor] = {}
        if material is not None:
            self.add_material(material)

    def add_material(
        self,
        material: MaterialDefinition,
        name: str | None = None,
        element_indices: Sequence[int] | torch.Tensor | None = None,
    ) -> str:
        """Assign a law to all or selected local rows. Overlapping contributions add."""
        if name is None:
            i = 0
            while f"material_{i}" in self.materials:
                i += 1
            name = f"material_{i}"
        if not isinstance(material, MaterialDefinition):
            raise TypeError("Expected a MaterialDefinition")
        if not isinstance(name, str) or not name or name in self.materials:
            raise ValueError(f"Empty or duplicate material name {name!r}")
        if element_indices is not None:
            self.material_element_indices[name] = self._region(name, element_indices)
        self.materials[name] = material
        return name

    def _region(self, name, element_indices):
        rows = indices(element_indices).flatten().unique(sorted=True)
        if rows.numel() and (rows[0] < 0 or rows[-1] >= len(self.elems)):
            raise ValueError(f"Invalid local element index for material {name!r}")
        return rows

    def delete_material(self, name: str | None = None) -> None:
        """Remove one named assignment or clear all assignments."""
        if name is None:
            self.materials.clear()
            self.material_element_indices.clear()
        else:
            del self.materials[name]
            self.material_element_indices.pop(name, None)

    def set_materials(
        self,
        mat: MaterialDefinition | dict[str, MaterialDefinition],
        name: str | None = None,
        element_indices: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Replace all laws with a dictionary or set one named contribution."""
        if isinstance(mat, dict):
            if element_indices is not None or name is not None:
                raise ValueError("A material dictionary defines the entire block")
            if any(
                not isinstance(k, str) or not k or not isinstance(v, MaterialDefinition)
                for k, v in mat.items()
            ):
                raise TypeError("Expected named material definitions")
            self.materials = dict(mat)
            self.material_element_indices.clear()
            return
        if name in self.materials:
            if not isinstance(mat, MaterialDefinition):
                raise TypeError("Expected a MaterialDefinition")
            if element_indices is not None:
                self.material_element_indices[name] = self._region(
                    name, element_indices
                )
            self.materials[name] = mat
            return
        self.add_material(mat, name, element_indices)

    def _material_name(self, name):
        if name is None:
            if len(self.materials) != 1:
                raise ValueError(
                    "Specify a material name unless exactly one law is assigned"
                )
            return next(iter(self.materials))
        return name

    def get_material(self, name: str | None = None) -> MaterialDefinition:
        return self.materials[self._material_name(name)]

    @property
    def material(self) -> MaterialDefinition:
        return self.get_material()

    def _native(self):
        rows = indices(self.elems)
        if rows.ndim != 2 or rows.shape[1] != self._width:
            raise ValueError(f"Expected connectivity [n,{self._width}]")
        block = call("create_" + type(self).__name__, rows, rows.numel(), None)
        for name, material in self.materials.items():
            region = self.material_element_indices.get(name)
            call(
                "ElementDefinition_add_material",
                block,
                material._native(),
                name,
                int(region is not None),
                region,
                0 if region is None else region.numel(),
            )
        return block

    @staticmethod
    def _read(handle):
        from . import _elements
        from .dimension3.element_energy import _energies

        model = _elements[call("ElementDefinition_get_type", handle)]
        block = model.Definition(call("ElementDefinition_get_connectivity", handle))
        for name in names(handle, "ElementDefinition_get_material"):
            material = MaterialDefinition._read(
                call("ElementDefinition_get_material", handle, name)
            )
            region = call("ElementDefinition_get_material_indices", handle, name)
            block.add_material(material, name, region)
        for name in names(handle, "Element3DDefinition_get_energy"):
            energy = call("Element3DDefinition_get_energy", handle, name)
            model = _energies[call("ElementEnergyDefinition_get_type", energy)]
            block.add_energy(model.Definition._read(energy), name)
        return block


class BaseElement(_ParameterizedComponent, EnergyProvider):
    """Base for element blocks contributing in part-local coordinates."""
