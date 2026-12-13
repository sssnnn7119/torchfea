from __future__ import annotations

import torch

from ..._ffi import call
from ...component import _add
from ...materials import (
    MaterialDefinition,
    MaterialsBase,
    MaterialsBaseRuntime,
    _materials,
)
from ..base import BaseElement, BaseElementRuntime, ElementDefinition, ElementParameters
from .element_energy import (
    ElementEnergy,
    ElementEnergyDefinition,
    ElementEnergyRuntime,
    _energies,
)


class Element3DParameters(ElementParameters):
    pass


class Element3DDefinition(ElementDefinition):
    def __init__(self, elems, material: MaterialDefinition | None = None):
        super().__init__(elems, material)
        self.energies: dict[str, ElementEnergyDefinition] = {}

    def add_energy(
        self, energy: ElementEnergyDefinition, name: str | None = None
    ) -> str:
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
        return model(
            call("Element3D_get_energy", self._handle, name), energy, self, name
        )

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
