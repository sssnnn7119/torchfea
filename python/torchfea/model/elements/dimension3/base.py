"""Three-dimensional isoparametric elements backed by LibTorch."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from torchfea import _native

from ..base import BaseElement
from .surfaces import initialize_surfaces

if TYPE_CHECKING:
    from torchfea.model.elements.dimension3.surfaces.basesurface import BaseSurface


class Element_3D(BaseElement):
    """
    Integrate three-dimensional solid elements using reference-cell quadrature.

    Attributes:
        gaussian_coordinates: Quadrature point coordinates in the reference cell.
        gaussian_weight_ref: Reference-cell quadrature weights.
        shape_function: Polynomial coefficients for the reference interpolation.
        num_nodes_per_elem: Number of local nodes in one element.
        _num_gaussian: Number of integration points per cell.
        num_surfaces: the number of surfaces of the element
        surfaceid_map: the mapping that maps the surface id to the node index of the
            element, which is used to extract the surface elements.
        _indices_force: Degree-of-freedom indices for scattering local force
            entries.
        _indices_matrix: COO row and column indices of the element tangent.
        _index_matrix_coalesce: Map from local tangent entries to unique sparse
            entries.
        shape_function_d0_gaussian: the shape functions of each guassian point
            [guassian, element, node]
        shape_function_d1_gaussian: First shape-function derivatives at the quadrature points.
        shape_function_d2_gaussian: Second shape-function derivatives at the quadrature points.
        gaussian_weight: Integration weights including the reference geometry
            factor.
        _dNW: the derivative of the shape function multiplied by the guassian weight
            [guassian, element, derivative, node]
    """

    @property
    def _dNW(self) -> torch.Tensor:
        """Return the native dNW value.

        Returns:
            The derivative of the shape function multiplied by the guassian weight.
        """
        return _native.element_3_d_get_d_nw(self._definition_fields)

    @_dNW.setter
    def _dNW(self, value: torch.Tensor) -> None:
        """Update the native dNW value.

        Args:
            value: The derivative of the shape function multiplied by the guassian weight.
        """
        _native.element_3_d_set_d_nw(self._definition_fields, value)

    @property
    def shape_function_d0_gaussian(self) -> torch.Tensor:
        """Return the native shape_function_d0_gaussian value.

        Returns:
            The shape functions of each guassian point.
        """
        return _native.element_3_d_get_shape_function_d0_gaussian(
            self._definition_fields
        )

    @shape_function_d0_gaussian.setter
    def shape_function_d0_gaussian(self, value: torch.Tensor) -> None:
        """Update the native shape_function_d0_gaussian value.

        Args:
            value: The shape functions of each guassian point.
        """
        _native.element_3_d_set_shape_function_d0_gaussian(
            self._definition_fields, value
        )

    @property
    def shape_function_d1_gaussian(self) -> torch.Tensor:
        """Return the native shape_function_d1_gaussian value.

        Returns:
            First shape-function derivatives at the quadrature points.
        """
        return _native.element_3_d_get_shape_function_d1_gaussian(
            self._definition_fields
        )

    @shape_function_d1_gaussian.setter
    def shape_function_d1_gaussian(self, value: torch.Tensor) -> None:
        """Update the native shape_function_d1_gaussian value.

        Args:
            value: First shape-function derivatives at the quadrature points.
        """
        _native.element_3_d_set_shape_function_d1_gaussian(
            self._definition_fields, value
        )

    @property
    def shape_function_d2_gaussian(self) -> torch.Tensor:
        """Return the native shape_function_d2_gaussian value.

        Returns:
            Second shape-function derivatives at the quadrature points.
        """
        return _native.element_3_d_get_shape_function_d2_gaussian(
            self._definition_fields
        )

    @shape_function_d2_gaussian.setter
    def shape_function_d2_gaussian(self, value: torch.Tensor) -> None:
        """Update the native shape_function_d2_gaussian value.

        Args:
            value: Second shape-function derivatives at the quadrature points.
        """
        _native.element_3_d_set_shape_function_d2_gaussian(
            self._definition_fields, value
        )

    gaussian_coordinates: torch.Tensor
    gaussian_weight_ref: torch.Tensor

    def __init_subclass__(cls) -> None:
        """Register the subclass when its definition is created."""
        super().__init_subclass__()
        data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]] = (
            _native.cell_data(
                torch.empty((), dtype=torch.float64, device="cpu"), cls.__name__
            )
        )
        coefficients: Any
        faces: Any
        coefficients, cls.gaussian_coordinates, cls.gaussian_weight_ref, faces = data
        cls.shape_function: list[torch.Tensor] = _native.cell_coefficients(
            coefficients, 3
        )
        cls.num_nodes_per_elem: int = coefficients.shape[0]
        cls._num_gaussian: int = len(cls.gaussian_coordinates)
        cls.num_surfaces: int = len(faces)
        cls.surfaceid_map: dict[int, list[int]] = {
            index: face.tolist() for index, face in enumerate(faces)
        }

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
        (
            self.shape_function_d0_gaussian,
            self.shape_function_d1_gaussian,
            self.shape_function_d2_gaussian,
            self.gaussian_weight,
            self._dNW,
        ) = _native.solid_geometry(
            nodes,
            self._elems,
            self.gaussian_coordinates.to(nodes),
            [s.to(nodes) for s in self.shape_function],
            self.gaussian_weight_ref.to(nodes),
        )
        self._indices_force, self._indices_matrix, self._index_matrix_coalesce = (
            _native.cell_indices(self._elems)
        )

    def get_gaussian_points(self, nodes: torch.Tensor) -> torch.Tensor:
        """
        Get the physical coordinates of the Gaussian points for the element.

        Args:
            nodes: Nodal coordinates in connectivity order.

        Returns:
            Physical coordinates of the Gaussian points for the element.
        """
        return _native.solid_positions(
            nodes, self._elems, self.gaussian_coordinates, self.shape_function[0]
        )

    def get_deformation_gradient(self, U: torch.Tensor) -> torch.Tensor:
        """
        Calculate the deformation gradient F at Gaussian points for the element.

        Args:
            U: Nodal displacement field.

        Returns:
            Deformation gradient F at Gaussian points for the element.
        """
        return _native.deformation_gradient(
            U, self._elems, self.shape_function_d1_gaussian
        )

    def get_mass_matrix(
        self, rotation_matrix: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Assemble the consistent mass matrix for the element.

        Args:
            rotation_matrix: Rotation mapping local vector components into the
                global frame.

        Returns:
            Sparse mass indices and their corresponding values.
        """
        values: torch.Tensor = _native.solid_mass(
            self.shape_function_d0_gaussian,
            self.gaussian_weight,
            self.density,
            self._index_matrix_coalesce,
            self._indices_matrix.shape[1],
            rotation_matrix,
        )
        return self._indices_matrix, values

    def get_potential_energy_density(self, U: torch.Tensor) -> torch.Tensor:
        """
        Calculate the potential energy density at Gaussian points for the element.

        Args:
            U: [num_nodes, 3], the nodal displacements

        Returns:
            torch.Tensor: [num_gaussian, num_elem], potential energy density at each Gaussian point
        """
        return _solid_material_response(self, U, True)

    def potential_Energy(
        self, RGC: torch.Tensor, rotation_matrix: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Integrate strain energy over the element block.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            rotation_matrix: Rotation mapping local vector components into the
                global frame.

        Returns:
            Potential Energy.
        """
        U: torch.Tensor = _native.local_displacement(RGC, rotation_matrix)
        W: torch.Tensor = self.get_potential_energy_density(U=U)
        return _native.integrate_field(self.gaussian_weight, W)

    def structural_Force(
        self,
        RGC: torch.Tensor,
        rotation_matrix: torch.Tensor | None = None,
        if_onlyforce: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """
        Assemble indexed internal forces and the optional element tangent.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            rotation_matrix: Rotation mapping local vector components into the
                global frame.
            if_onlyforce: Whether to omit assembly of the tangent matrix.

        Returns:
            Indexed element forces and, when requested, sparse tangent
            contributions.
        """
        return tuple(
            _native.solid_stiffness(
                RGC,
                rotation_matrix,
                if_onlyforce,
                self.shape_function_d1_gaussian,
                self._dNW,
                self._index_matrix_coalesce,
                self._indices_force,
                self._indices_matrix,
                callback=lambda operation, local: self.components_Solid(local),
            )
        )

    def components_Solid(self, U: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate material stress and tangent at each integration point.

        Args:
            U: Nodal displacement field.

        Returns:
            Material stress and tangent at each integration point.
        """
        return _solid_material_response(self, U, False)

    def get_volumn(self, U: torch.Tensor | None = None) -> torch.Tensor:
        """
        Integrate the element volumes from the quadrature weights.

        Args:
            U: Nodal displacement field.

        Returns:
            Integrated volume of each element.
        """
        return _native.solid_volume(
            self.gaussian_weight,
            None if U is None else self.get_deformation_gradient(U),
        )

    def set_required_DoFs(self, RGC_remain_index: np.ndarray) -> np.ndarray:
        """
        Modify the RGC_remain_index

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        _native.mark_components(
            torch.from_numpy(RGC_remain_index), self._elems, None, True
        )
        return RGC_remain_index

    def extract_boundary_surface_set(self) -> list[tuple[np.ndarray, int]]:
        """
        Extract exterior face groups within this element block.

        The row indices within each group are in local element order.

        Returns:
            Boundary face groups from tet connectivity.
        """
        groups: list[torch.Tensor] = _native.exterior_faces(
            self._elems, type(self).__name__
        )
        return [
            (rows.numpy(), side) for side, rows in enumerate(groups) if rows.numel()
        ]

    def extract_surface(
        self, surface_ind: int, elems_ind: torch.Tensor
    ) -> list[BaseSurface]:
        """
        Build surface cells from a selected element side.

        Args:
            surface_ind: Side identifier within the parent element.
            elems_ind: Indices selecting the parent elements from which to extract faces.

        Returns:
            Surface cells from a selected element side.
        """
        faces: torch.Tensor = _native.select_faces(
            self._elems,
            self._elems_index,
            torch.as_tensor(elems_ind, device="cpu"),
            type(self).__name__,
            surface_ind,
        )
        return [initialize_surfaces(faces)] if faces.shape[0] else []


def _solid_material_response(
    block: Element_3D, displacement: torch.Tensor, energy: bool, /
) -> Any:
    """Evaluate registered constitutive laws.

    Args:
        block: Solid element block supplying geometry and material callbacks.
        displacement: Nodal displacement field.
        energy: Request energy density or the stress and tangent pair.

    Returns:
        Energy density or the first Piola stress and analytic tangent.
    """

    def evaluate(operation: int, request: tuple[str, list[torch.Tensor]]) -> Any:
        """Call the registered material with its selected deformation fields."""
        name, fields = request
        material = block.materials[name]
        if energy:
            return material.strain_energy_density_C3(F=fields[0])
        return material.material_Constitutive_C3(
            **dict(zip(("F", "J", "Jneg", "invF", "I1"), fields, strict=True))
        )

    response = _native.material_response(
        *block._definition_fields.material_contributions(),
        block.get_deformation_gradient(displacement),
        energy,
        callback=evaluate,
    )
    return response[0] if energy else tuple(response)
