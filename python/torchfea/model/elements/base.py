from __future__ import annotations

from collections.abc import Iterator, ValuesView
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ...interfaces import Serializable
from . import materials

if TYPE_CHECKING:
    from torchfea.model.elements.materials.base import Materials_Base


class BaseElement(Serializable):
    """
    Define element connectivity, material regions and assembly interfaces.

    Attributes:
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
        materials: Named constitutive definitions associated with this model or block.
        material_element_indices: Local element rows assigned to each material region.
    """

    _serialized_attributes_exclude: list[str] = [
        "_indices_matrix",
        "_indices_force",
        "_index_matrix_coalesce",
        "gaussian_weight",
        "shape_function_gaussian",
    ]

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
        super().__init__()

        self.shape_function_gaussian: list[torch.Tensor]
        """
            the shape of shape_function at each guassian point
        """

        self.gaussian_weight: torch.Tensor
        """
        the weight of each guassian point
            [
                g, the num of guassian point
            ]
        """
        self._elems_index: torch.Tensor = torch.as_tensor(elems_index, device="cpu")
        """
            the index of the element
        """
        self._elems: torch.Tensor = torch.as_tensor(elems, device="cpu")
        """
            [elem, N]\n
            the element connectivity 
        """

        # Materials are managed as a dict so one element can aggregate multiple
        # material contributions in energy/force/stiffness calculations.
        self.materials: dict[str, materials.Materials_Base] = {}
        # Optional element-local material regions.  When populated, each
        # element contributes through exactly one named material instead of
        # summing every material in the block.  The UI uses this for Abaqus
        # style material-to-element-set assignments.
        self.material_element_indices: dict[str, np.ndarray] = {}

        self._density: torch.Tensor = None
        """
            the density of the element
        """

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
        pass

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
        pass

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
        pass

    def _iter_material_values(self) -> ValuesView[Materials_Base]:
        """
        Iterate the named materials assigned to this element block.

        Returns:
            Iter material values.
        """
        if not isinstance(self.materials, dict):
            raise TypeError("materials must be a dict[str, Materials_Base]")
        return self.materials.values()

    def _iter_material_contributions(
        self,
    ) -> Iterator[tuple[Materials_Base, np.ndarray | None]]:
        """
        Yield ``(material, local element indices)`` contributions.

        Empty assignments apply every named material to the whole element
        block; populated assignments select element regions.

        Yields:
            ``(material, local element indices)`` contributions.
        """
        assignments: Any = self.material_element_indices
        if not assignments:
            yield from ((material, None) for material in self._iter_material_values())
            return
        for name, material in self.materials.items():
            indices: np.ndarray = np.asarray(assignments[name], dtype=int).ravel()
            if len(indices):
                yield material, indices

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

        if isinstance(mat, dict):
            self.materials = dict(mat)
            self.material_element_indices = {}
            if element_indices is not None:
                raise ValueError(
                    "element_indices cannot accompany a material dictionary."
                )
            return

        if not isinstance(mat, materials.Materials_Base):
            raise TypeError("mat must be Materials_Base or dict[str, Materials_Base]")

        if name is None:
            name = f"material-{len(self.materials)}"

        self.materials[name] = mat
        if element_indices is not None:
            indices: np.ndarray = np.asarray(element_indices, dtype=int).ravel()
            if np.any(indices < 0) or np.any(indices >= len(self._elems)):
                raise ValueError(
                    f"Material '{name}' contains an out-of-range element index."
                )
            self.material_element_indices[name] = np.unique(indices)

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
