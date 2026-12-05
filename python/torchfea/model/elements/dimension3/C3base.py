"""Three-dimensional isoparametric elements backed by LibTorch."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ..base import BaseElement
from .surfaces import initialize_surfaces

if TYPE_CHECKING:
    from torchfea.model.elements.dimension3.surfaces.basesurface import BaseSurface


class Element_3D(BaseElement):
    """
    Integrate three-dimensional solid elements using reference-cell quadrature.

    Attributes:
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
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

    gaussian_coordinates: torch.Tensor
    gaussian_weight_ref: torch.Tensor
    _indices_force: torch.Tensor
    _indices_matrix: torch.Tensor
    _index_matrix_coalesce: torch.Tensor
    shape_function_d0_gaussian: torch.Tensor
    shape_function_d1_gaussian: torch.Tensor
    shape_function_d2_gaussian: torch.Tensor
    gaussian_weight: torch.Tensor
    _dNW: torch.Tensor
    _serialized_attributes_exclude: list[str] = [
        "shape_function_d0_gaussian",
        "shape_function_d1_gaussian",
        "shape_function_d2_gaussian",
        "_dNW",
        "_dNdNW",
    ]

    def __init_subclass__(cls) -> None:
        """Register the subclass when its definition is created."""
        super().__init_subclass__()
        data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]] = (
            torch.ops.torchfea.cell_data(
                torch.empty((), dtype=torch.float64, device="cpu"), cls.__name__
            )
        )
        coefficients: Any
        faces: Any
        coefficients, cls.gaussian_coordinates, cls.gaussian_weight_ref, faces = data
        cls.shape_function: list[torch.Tensor] = torch.ops.torchfea.cell_coefficients(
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
        self._pre_load_gaussian(nodes)
        (self._indices_force, self._indices_matrix, self._index_matrix_coalesce) = (
            torch.ops.torchfea.cell_indices(self._elems)
        )

    def _pre_load_gaussian(self, nodes: torch.Tensor) -> None:
        """
        Pre-compute shape function values & derivatives at Gaussian points.

        Args:
            nodes: Nodal coordinates in connectivity order.
        """
        (
            self.shape_function_d0_gaussian,
            self.shape_function_d1_gaussian,
            self.shape_function_d2_gaussian,
            self.gaussian_weight,
            self._dNW,
        ) = torch.ops.torchfea.solid_geometry(
            nodes,
            self._elems,
            self.gaussian_coordinates.to(nodes),
            [item.to(nodes) for item in self.shape_function],
            self.gaussian_weight_ref.to(nodes),
        )

    def _get_interpolation_coordinates(self, nodes: torch.Tensor) -> torch.Tensor:
        """
        Generate interpolation coordinates for shape functions.

        Args:
            nodes: Nodal coordinates in connectivity order.

        Returns:
            Get interpolation coordinates.
        """
        return torch.ops.torchfea.cell_basis(nodes, self.shape_function[0].shape[-1])

    def get_gaussian_points(self, nodes: torch.Tensor) -> torch.Tensor:
        """
        Get the physical coordinates of the Gaussian points for the element.

        Args:
            nodes: Nodal coordinates in connectivity order.

        Returns:
            Physical coordinates of the Gaussian points for the element.
        """
        local: torch.Tensor = self.gaussian_coordinates.to(nodes)
        basis: torch.Tensor = self._get_interpolation_coordinates(local)
        return torch.einsum(
            "gm,am,eai->gei",
            basis,
            self.shape_function[0].to(nodes),
            nodes[self._elems],
        )

    def get_deformation_gradient(self, U: torch.Tensor) -> torch.Tensor:
        """
        Calculate the deformation gradient F at Gaussian points for the element.

        Args:
            U: Nodal displacement field.

        Returns:
            Deformation gradient F at Gaussian points for the element.
        """
        return torch.ops.torchfea.deformation_gradient(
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
        values: torch.Tensor = torch.ops.torchfea.solid_mass(
            self.shape_function_d0_gaussian,
            self.gaussian_weight,
            self.density,
            self._index_matrix_coalesce,
            self._indices_matrix.shape[1],
            rotation_matrix,
        )
        return self._indices_matrix, values

    def _get_EpdUe_EpdUe2(
        self, U: torch.Tensor, if_onlyforce: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate the first and second derivatives of the potential energy with respect to the nodal displacements U.

        Args:
            U: Nodal displacement field.
            if_onlyforce: Whether to omit assembly of the tangent matrix.

        Returns:
            Element force, accompanied by its analytic tangent when requested.
        """
        stress: torch.Tensor
        tangent: torch.Tensor
        stress, tangent = self.components_Solid(U)
        result: list[torch.Tensor] = torch.ops.torchfea.solid_response(
            stress, tangent, self.shape_function_d1_gaussian, self._dNW, if_onlyforce
        )
        return result[0] if if_onlyforce else tuple(result)

    def get_potential_energy_density(self, U: torch.Tensor) -> torch.Tensor:
        """
        Calculate the potential energy density at Gaussian points for the element.

        Args:
            U: [num_nodes, 3], the nodal displacements

        Returns:
            torch.Tensor: [num_gaussian, num_elem], potential energy density at each Gaussian point
        """
        F: torch.Tensor = self.get_deformation_gradient(U=U)
        W: torch.Tensor = torch.zeros(
            [self._num_gaussian, self._elems.shape[0]], device=F.device, dtype=F.dtype
        )
        for mat_now, element_indices in self._iter_material_contributions():
            if element_indices is None:
                W = W + mat_now.strain_energy_density_C3(F=F)
                continue
            indices: torch.Tensor = torch.as_tensor(
                element_indices, dtype=torch.long, device=F.device
            )
            contribution: Any = mat_now.strain_energy_density_C3(F=F[:, indices])
            W = W + torch.zeros_like(W).index_copy(1, indices, contribution)
        return W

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
        U: torch.Tensor = RGC
        if rotation_matrix is not None:
            U = torch.einsum("ij,aj->ai", rotation_matrix.T, U)
        W: torch.Tensor = self.get_potential_energy_density(U=U)
        Ea: torch.Tensor = torch.einsum("ge,ge->", W, self.gaussian_weight)
        return Ea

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
        U: torch.Tensor = RGC
        if rotation_matrix is not None:
            U = torch.einsum("ij,aj->ai", rotation_matrix.T, U)
        result: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = (
            self._get_EpdUe_EpdUe2(U=U, if_onlyforce=if_onlyforce)
        )
        if if_onlyforce:
            Relement: (
                torch.Tensor | tuple[torch.Tensor, torch.Tensor] | torch.Tensor
            ) = result
            if rotation_matrix is not None:
                Relement = torch.einsum("mj,aje->ame", rotation_matrix, Relement)
            return (self._indices_force, Relement.flatten())
        if rotation_matrix is not None:
            Relement = torch.einsum("mj,aje->ame", rotation_matrix, result[0])
            Ka_element: torch.Tensor = torch.einsum(
                "mj,ajbke,nk->ambne", rotation_matrix, result[1], rotation_matrix
            )
        else:
            Relement = result[0]
            Ka_element = result[1]
        values: torch.Tensor = torch.zeros([self._indices_matrix.shape[1]]).scatter_add(
            0, self._index_matrix_coalesce, Ka_element.flatten()
        )
        return (self._indices_force, Relement.flatten(), self._indices_matrix, values)

    def components_Solid(self, U: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate material stress and tangent at each integration point.

        Args:
            U: Nodal displacement field.

        Returns:
            Material stress and tangent at each integration point.
        """
        F: torch.Tensor = self.get_deformation_gradient(U=U)
        invF: torch.Tensor = F.inverse()
        J: torch.Tensor = F.det()
        Jneg: torch.Tensor = J ** (-2 / 3)
        I1: torch.Tensor = (F**2).sum([-1, -2]) * Jneg
        s: torch.Tensor = torch.zeros_like(F)
        C: torch.Tensor = torch.zeros(
            [s.shape[0], s.shape[1], 3, 3, 3, 3], device=F.device, dtype=F.dtype
        )
        for mat_now, element_indices in self._iter_material_contributions():
            if element_indices is None:
                s_now: Any
                C_now: Any
                s_now, C_now = mat_now.material_Constitutive_C3(
                    F=F, J=J, Jneg=Jneg, invF=invF, I1=I1
                )
                s = s + s_now
                C = C + C_now
                continue
            indices: torch.Tensor = torch.as_tensor(
                element_indices, dtype=torch.long, device=F.device
            )
            s_now, C_now = mat_now.material_Constitutive_C3(
                F=F[:, indices],
                J=J[:, indices],
                Jneg=Jneg[:, indices],
                invF=invF[:, indices],
                I1=I1[:, indices],
            )
            s = s.index_add(1, indices, s_now)
            C = C.index_add(1, indices, C_now)
        return (s, C)

    def get_volumn(self, U: torch.Tensor | None = None) -> torch.Tensor:
        """
        Integrate the element volumes from the quadrature weights.

        Args:
            U: Nodal displacement field.

        Returns:
            Integrated volume of each element.
        """
        if U is None:
            return self.gaussian_weight.sum()
        else:
            F: torch.Tensor = self.get_deformation_gradient(U=U)
            J: torch.Tensor = F.det()
            return (self.gaussian_weight * J).sum()

    def set_required_DoFs(self, RGC_remain_index: np.ndarray) -> np.ndarray:
        """
        Modify the RGC_remain_index

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        RGC_remain_index[self._elems.unique().cpu().numpy()] = True
        return RGC_remain_index

    def extract_boundary_surface_set(self) -> list[tuple[torch.Tensor, int]]:
        """
        Extract boundary face groups from tet connectivity.

        Returns a list of (element_tags, face_index) tuples for each
        tetrahedron face that lies on the exterior boundary.

        Returns:
            Boundary face groups from tet connectivity.
        """
        face_defs: dict[int, list[int]] = self.surfaceid_map
        num_surfaces: int = self.num_surfaces
        surface_counter: dict[tuple[int], int] = {}
        for sfidx in range(num_surfaces):
            face_nodes: torch.Tensor = self._elems[:, face_defs[sfidx]]
            for face in face_nodes:
                sorted_face: tuple[Any, ...] = tuple(sorted(face.cpu().numpy()))
                surface_counter[sorted_face] = surface_counter.get(sorted_face, 0) + 1
        surface_sets: list[tuple[torch.Tensor, int]] = []
        for sfidx in range(num_surfaces):
            face_nodes = self._elems[:, face_defs[sfidx]]
            surf_now: list[Any] = []
            for elemidx, face in enumerate(face_nodes):
                sorted_face = tuple(sorted(face.cpu().numpy()))
                if surface_counter[sorted_face] == 1:
                    surf_now.append(elemidx)
            if len(surf_now) > 0:
                surface_sets.append((np.array(surf_now, dtype=np.int64), sfidx))
        return surface_sets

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
        index_now: np.ndarray = np.where(
            np.isin(self._elems_index.cpu().numpy(), elems_ind)
        )[0]
        if index_now.shape[0] == 0:
            return []
        if surface_ind in self.surfaceid_map:
            face_elems: torch.Tensor = self._elems[index_now][
                :, self.surfaceid_map[surface_ind]
            ]
            return [initialize_surfaces(face_elems)]
        else:
            raise ValueError(f"Surface index {surface_ind} not found in surfaceid_map.")
