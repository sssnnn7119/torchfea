"""Solid blocks use block-local rows and zero-based node connectivity."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence

import torch

from ._ffi import call, indices, names
from .component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    EmptyParameters,
    EnergyProvider,
    Runtime,
    _add,
)
from .materials import (
    MaterialDefinition,
    MaterialsBase,
    MaterialsBaseRuntime,
    _materials,
)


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
        self.elems = indices(elems).clone()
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


class BaseElementRuntime(EnergyProvider):
    pass


class BaseElement(Component):
    _lookup = "get_element"


class Element3DParameters(ElementParameters):
    pass


class ElementEnergyParameters(ComponentParameters):
    pass


class ElementEnergyDefinition(ComponentDefinition):
    pass


class ElementEnergyRuntime(Runtime):
    def get_potential_energy(self, u: torch.Tensor) -> torch.Tensor:
        """Integrated contribution for local displacements [E,A,3]."""
        return call("ElementEnergyRuntime_get_potential_energy", self._handle, u)

    def get_force_and_tangent(
        self, u: torch.Tensor, tangent: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Local force [E,A,3] and optional tangent [E,A,A,3,3]."""
        return call("ElementEnergyRuntime_get_force_and_tangent", self._handle, u, tangent)


class ElementEnergy(Component):
    _lookup = "get_energy"


_energies: dict[str, type[ElementEnergy]] = {}


class Element3DDefinition(ElementDefinition):
    def __init__(self, elems, material: MaterialDefinition | None = None):
        super().__init__(elems, material)
        self.energies: dict[str, ElementEnergyDefinition] = {}

    def add_energy(self, energy: ElementEnergyDefinition, name: str | None = None) -> str:
        """Attach a block-wide contribution independent of material regions."""
        return _add(self.energies, energy, name, ElementEnergyDefinition)

    def get_energy(self, name: str) -> ElementEnergyDefinition:
        return self.energies[name]

    def delete_energy(self, name: str) -> None:
        del self.energies[name]

    def _native(self):
        block = super()._native()
        for name, energy in self.energies.items():
            call("Element3DDefinition_add_energy", block, energy._native(), name)
        return block


class Element3DRuntime(BaseElementRuntime):
    _family = "Element3DRuntime"

    @property
    def energies(self) -> dict[str, ElementEnergyRuntime]:
        return {name: self.get_energy(name) for name in self._definition.energies}

    def get_energy(self, name: str) -> ElementEnergyRuntime:
        energy = self._definition.get_energy(name)
        model = _energies[type(energy).__name__.removesuffix("Definition")]
        return model.Runtime(
            call("Element3DRuntime_get_energy", self._handle, name), energy, self.device
        )

    def get_jacobian(self) -> torch.Tensor:
        return call("Element3DRuntime_get_jacobian", self._handle)

    def get_gradients(self) -> torch.Tensor:
        return call("Element3DRuntime_get_gradients", self._handle)

    def get_weights(self) -> torch.Tensor:
        return call("Element3DRuntime_get_weights", self._handle)

    def get_gaussian_points(self) -> torch.Tensor:
        """Reference integration points [element,q,3]."""
        return call("Element3DRuntime_get_gaussian_points", self._handle)

    def get_shape_functions(self) -> torch.Tensor:
        """Interpolation values [q,node]."""
        return call("Element3DRuntime_get_shape_functions", self._handle)

    def get_shape_hessians(self) -> torch.Tensor:
        """Physical shape function Hessians [element,q,node,3,3]."""
        return call("Element3DRuntime_get_shape_hessians", self._handle)

    def get_deformation_gradient(self, displacement: torch.Tensor) -> torch.Tensor:
        """Deformation gradients [element,q,3,3]."""
        return call(
            "Element3DRuntime_get_deformation_gradient", self._handle, displacement
        )

    def get_strain_energy_density(self, displacement: torch.Tensor) -> torch.Tensor:
        """Energy per reference volume [element,q]."""
        return call(
            "Element3DRuntime_get_strain_energy_density", self._handle, displacement
        )

    def get_first_piola_stress(self, displacement: torch.Tensor) -> torch.Tensor:
        """First Piola stress [element,q,3,3]."""
        return call(
            "Element3DRuntime_get_first_piola_stress", self._handle, displacement
        )

    def get_num_elements(self) -> int:
        return call("Element3DRuntime_get_num_elements", self._handle)

    def get_num_nodes_per_element(self) -> int:
        return call("Element3DRuntime_get_num_nodes_per_element", self._handle)

    @property
    def materials(self) -> dict[str, MaterialsBaseRuntime]:
        return {key: self.get_material(key) for key in self._definition.materials}

    def get_material(self, name: str | None = None) -> MaterialsBaseRuntime:
        name = self._definition._material_name(name)
        mat = self._definition.materials[name]
        return _materials[type(mat).__name__.removesuffix("Definition")].Runtime(
            call("Element3DRuntime_get_material", self._handle, name), mat, self.device
        )


class Element3D(BaseElement):
    @property
    def energies(self) -> dict[str, ElementEnergy]:
        return {name: self.get_energy(name) for name in self._definition.energies}

    def get_energy(self, name: str) -> ElementEnergy:
        energy = self._definition.get_energy(name)
        model = _energies[type(energy).__name__.removesuffix("Definition")]
        return model(call("Element3D_get_energy", self._handle, name), energy, self, name)

    def get_surface_nodes(self) -> tuple[tuple[int, ...], ...]:
        """Local node indices for each face in Abaqus face order."""
        return tuple(
            tuple(call("Element3D_get_surface_nodes", self._handle, i).tolist())
            for i in range(call("Element3D_get_surface_count", self._handle))
        )

    def get_gaussian_points(self) -> torch.Tensor:
        """Current reference integration points [element,q,3] before runtime construction."""
        return call("Element3D_get_gaussian_points", self._handle)

    @property
    def materials(self) -> dict[str, MaterialsBase]:
        return {key: self.get_material(key) for key in self._definition.materials}

    def get_material(self, name: str | None = None) -> MaterialsBase:
        name = self._definition._material_name(name)
        mat = self._definition.materials[name]
        return _materials[type(mat).__name__.removesuffix("Definition")](
            call("Element3D_get_material", self._handle, name), mat, self, name
        )

    @property
    def material(self) -> MaterialsBase:
        return self.get_material()


class C3D4Parameters(Element3DParameters):
    pass


class C3D4Definition(Element3DDefinition):
    _width = 4


class C3D4Runtime(Element3DRuntime):
    pass


class C3D4(Element3D):
    Definition = C3D4Definition
    Parameters = C3D4Parameters
    Runtime = C3D4Runtime


class C3D6Parameters(Element3DParameters):
    pass


class C3D6Definition(Element3DDefinition):
    _width = 6


class C3D6Runtime(Element3DRuntime):
    pass


class C3D6(Element3D):
    Definition = C3D6Definition
    Parameters = C3D6Parameters
    Runtime = C3D6Runtime


class C3D8Parameters(Element3DParameters):
    pass


class C3D8Definition(Element3DDefinition):
    _width = 8


class C3D8Runtime(Element3DRuntime):
    pass


class C3D8(Element3D):
    Definition = C3D8Definition
    Parameters = C3D8Parameters
    Runtime = C3D8Runtime


class C3D10Parameters(Element3DParameters):
    pass


class C3D10Definition(Element3DDefinition):
    _width = 10


class C3D10Runtime(Element3DRuntime):
    pass


class C3D10(Element3D):
    Definition = C3D10Definition
    Parameters = C3D10Parameters
    Runtime = C3D10Runtime


class C3D15Parameters(Element3DParameters):
    pass


class C3D15Definition(Element3DDefinition):
    _width = 15


class C3D15Runtime(Element3DRuntime):
    pass


class C3D15(Element3D):
    Definition = C3D15Definition
    Parameters = C3D15Parameters
    Runtime = C3D15Runtime


class C3D20Parameters(Element3DParameters):
    pass


class C3D20Definition(Element3DDefinition):
    _width = 20


class C3D20Runtime(Element3DRuntime):
    pass


class C3D20(Element3D):
    Definition = C3D20Definition
    Parameters = C3D20Parameters
    Runtime = C3D20Runtime


_elements = {cls.__name__: cls for cls in (C3D4, C3D6, C3D8, C3D10, C3D15, C3D20)}


def _model(definition, order):
    name = type(definition).__name__.removesuffix("Definition")
    if order > 1:
        name = {"C3D4": "C3D10", "C3D6": "C3D15", "C3D8": "C3D20"}.get(name, name)
    return _elements[name]
