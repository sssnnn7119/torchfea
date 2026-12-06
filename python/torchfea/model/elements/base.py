from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from torchfea import _native
from torchfea.model._registry import _index_tensors

from ..._binding import BindingOwner
from .._registry import IndexSets, MaterialRows, Registry, registry_view
from . import materials

if TYPE_CHECKING:
    from torchfea.model.elements.materials.base import Materials_Base


class BaseElement(BindingOwner):
    """
    Define element connectivity, material regions and assembly interfaces.

    Attributes:
        materials: Named constitutive definitions associated with this model or block.
        material_element_indices: Local element rows assigned to each material region.
    """

    @property
    def _elems(self) -> torch.Tensor:
        """Return the native elems value.

        Returns:
            Elems.
        """
        return _native.base_element_get_elems(self._definition_fields)

    @_elems.setter
    def _elems(self, value: torch.Tensor) -> None:
        """Update the native elems value.

        Args:
            value: Elems.
        """
        _native.base_element_set_elems(self._definition_fields, value)

    @property
    def _elems_index(self) -> torch.Tensor:
        """Return the native elems_index value.

        Returns:
            Elems index.
        """
        return _native.base_element_get_elems_index(self._definition_fields)

    @_elems_index.setter
    def _elems_index(self, value: torch.Tensor) -> None:
        """Update the native elems_index value.

        Args:
            value: Elems index.
        """
        _native.base_element_set_elems_index(self._definition_fields, value)

    @property
    def _density(self) -> torch.Tensor | float | int | None:
        """Return the native density value.

        Returns:
            Density.
        """
        return _native.base_element_get_density(self._definition_fields)

    @_density.setter
    def _density(self, value: torch.Tensor | float | None) -> None:
        """Update the native density value.

        Args:
            value: Density.
        """
        _native.base_element_set_density(self._definition_fields, value)

    @property
    def gaussian_weight(self) -> torch.Tensor:
        """Return the native gaussian_weight value.

        Returns:
            Gaussian weight.
        """
        return _native.base_element_get_gaussian_weight(self._definition_fields)

    @gaussian_weight.setter
    def gaussian_weight(self, value: torch.Tensor) -> None:
        """Update the native gaussian_weight value.

        Args:
            value: Gaussian weight.
        """
        _native.base_element_set_gaussian_weight(self._definition_fields, value)

    @property
    def _indices_force(self) -> torch.Tensor:
        """Return the native indices_force value.

        Returns:
            Indices force.
        """
        return _native.base_element_get_indices_force(self._definition_fields)

    @_indices_force.setter
    def _indices_force(self, value: torch.Tensor) -> None:
        """Update the native indices_force value.

        Args:
            value: Indices force.
        """
        _native.base_element_set_indices_force(self._definition_fields, value)

    @property
    def _indices_matrix(self) -> torch.Tensor:
        """Return the native indices_matrix value.

        Returns:
            Indices matrix.
        """
        return _native.base_element_get_indices_matrix(self._definition_fields)

    @_indices_matrix.setter
    def _indices_matrix(self, value: torch.Tensor) -> None:
        """Update the native indices_matrix value.

        Args:
            value: Indices matrix.
        """
        _native.base_element_set_indices_matrix(self._definition_fields, value)

    @property
    def _index_matrix_coalesce(self) -> torch.Tensor:
        """Return the native index_matrix_coalesce value.

        Returns:
            Index matrix coalesce.
        """
        return _native.base_element_get_index_matrix_coalesce(self._definition_fields)

    @_index_matrix_coalesce.setter
    def _index_matrix_coalesce(self, value: torch.Tensor) -> None:
        """Update the native index_matrix_coalesce value.

        Args:
            value: Index matrix coalesce.
        """
        _native.base_element_set_index_matrix_coalesce(self._definition_fields, value)

    shape_function_gaussian: list[torch.Tensor]

    @property
    def materials(self) -> Registry[Materials_Base]:
        """Return the live materials collection on the native definition."""
        return registry_view(
            self,
            _native.base_element_get_materials,
            _native.base_element_get_materials(self._definition_fields),
        )

    @materials.setter
    def materials(self, values: Mapping[str, Materials_Base]) -> None:
        """Replace the materials registered on this definition.

        Args:
            values: Child objects keyed by registration name.
        """
        registry = Registry(_native.DefinitionRegistry())
        registry.replace(values)
        _native.base_element_set_materials(self._definition_fields, registry._native)
        self._registry_wrappers[_native.base_element_get_materials] = registry._bindings

    shape_function: list[torch.Tensor]
    """
        the shape functions of the element
    """

    _num_gaussian: int
    """
        the number of guassian points
    """

    num_nodes_per_elem: int
    """ 
        the number of nodes per element
    """

    gaussian_weight_ref: torch.Tensor
    """        the weight of each guassian point"""

    gaussian_coordinates: torch.Tensor
    """the coordinates of gaussian points in the reference space"""

    def __init__(self, elems_index: torch.Tensor, elems: torch.Tensor) -> None:
        """
        Initialize Base Element with the supplied configuration.

        Args:
            elems_index: Element indices within the parent part.
            elems: Zero-based element connectivity in node order.
        """
        _native.base_element_init(
            self._definition_fields,
            torch.as_tensor(elems_index, device="cpu"),
            torch.as_tensor(elems, device="cpu"),
        )

    @property
    def density(self) -> torch.Tensor:
        """
        Return mass per unit reference volume.

        Returns:
            Mass per unit reference volume.
        """
        return self._density

    @density.setter
    def density(self, value: np.ndarray | torch.Tensor) -> None:
        """
        Set mass per unit reference volume.

        Args:
            value: Mass per unit reference volume.
        """
        if isinstance(value, np.ndarray):
            value = torch.tensor(value, device="cpu")
        self._density = value.cpu() if torch.is_tensor(value) else value

    def get_gaussian_points(self, nodes: torch.Tensor) -> torch.Tensor:
        """
        get the gaussian points of the element

        Args:
            nodes: Nodal coordinates in connectivity order.

        Returns:
            Gaussian points of the element.
        """
        raise NotImplementedError(
            "The gaussian points of the element is not implemented yet"
        )

    def initialize(self, nodes: torch.Tensor, *args: Any, **kwargs: Any) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            nodes: Nodal coordinates in connectivity order.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.
        """

    def get_mass_matrix(
        self, rotation_matrix: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        get the mass matrix of the element

        Args:
            rotation_matrix: Rotation mapping local vector components into the
                global frame.

        Returns:
            indices (torch.Tensor): the indices of the mass matrix M (torch.Tensor):
            the mass matrix of the element
        """
        raise NotImplementedError(
            "The mass matrix of the element is not implemented yet"
        )

    def potential_Energy(self, RGC: torch.Tensor) -> torch.Tensor:
        """
        Integrate strain energy over the element block.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Strain energy integrated over the block.
        """

    def structural_Force(
        self,
        RGC: torch.Tensor,
        rotation_matrix: torch.Tensor,
        if_onlyforce: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        """
        Assemble indexed internal forces and the optional element tangent.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            rotation_matrix: Rotation mapping local vector components into the
                global frame.
            if_onlyforce: Whether to omit assembly of the tangent matrix.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.

        Returns:
            Indexed internal forces and, when requested, the sparse element tangent.
        """

    @property
    def material_element_indices(self) -> IndexSets:
        """Return the live material-region rows owned by this native block."""
        return MaterialRows(self._definition_fields)

    @material_element_indices.setter
    def material_element_indices(self, tables: Mapping[str, np.ndarray]) -> None:
        """Replace the material-region rows.

        Args:
            tables: Local element rows for each material.
        """
        _native.base_element_replace_material_element_indices(
            self._definition_fields, _index_tensors(tables)
        )

    def set_materials(
        self,
        mat: materials.Materials_Base | dict[str, materials.Materials_Base],
        name: str | None = None,
        element_indices: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        """
        Set materials of the element.

        Args:
            mat: one material or a dict of materials
            name: key when setting a single material; auto-generated if None
            element_indices: optional local element ids assigned to this material
        """

        if isinstance(mat, Mapping):
            if element_indices is not None:
                raise ValueError(
                    "element_indices cannot accompany a material dictionary."
                )
            self.materials = dict(mat)
            self.material_element_indices = {}
            return

        if not isinstance(mat, materials.Materials_Base):
            raise TypeError("mat must be Materials_Base or dict[str, Materials_Base]")

        if name is None:
            name = f"material-{len(self.materials)}"

        if element_indices is not None:
            indices: torch.Tensor = torch.as_tensor(element_indices, device="cpu")
            self.material_element_indices[name] = _native.material_rows(
                indices, len(self._elems), name
            ).numpy()
        self.materials[name] = mat

    def delete_material(self, name: str | None = None) -> None:
        """
        Delete one material by name, or clear all when name is None.

        Args:
            name: Name used for registration or lookup.
        """
        mats: dict[str, Materials_Base] = self.materials

        if name is None:
            mats.clear()
            self.material_element_indices.clear()
            return
        if name not in mats:
            raise ValueError(f"Material '{name}' not found in this element")
        del mats[name]
        self.material_element_indices.pop(name, None)

    def set_required_DoFs(self, RGC_remain_index: np.ndarray) -> np.ndarray:
        """
        Modify the RGC_remain_index

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """

    def refine_RGC(self, RGC: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        """
        refine the RGC of the element

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            nodes: Nodal coordinates in connectivity order.

        Returns:
            Refine RGC.
        """
        return RGC
