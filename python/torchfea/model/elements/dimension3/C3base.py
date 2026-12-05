"""Three-dimensional isoparametric elements backed by LibTorch."""

import numpy as np
import torch

from ..base import BaseElement
from .surfaces import initialize_surfaces


class Element_3D(BaseElement):
    _serialized_attributes_exclude = [
        "shape_function_d0_gaussian",
        "shape_function_d1_gaussian",
        "shape_function_d2_gaussian",
        "_dNW",
        "_dNdNW",
    ]

    def __init_subclass__(cls):
        super().__init_subclass__()
        data = torch.ops.torchfea.cell_data(
            torch.empty((), dtype=torch.float64, device="cpu"), cls.__name__
        )
        coefficients, cls.gaussian_coordinates, cls.gaussian_weight_ref, faces = data
        cls.shape_function = torch.ops.torchfea.cell_coefficients(coefficients, 3)
        cls.num_nodes_per_elem = coefficients.shape[0]
        cls._num_gaussian = len(cls.gaussian_coordinates)
        cls.num_surfaces = len(faces)
        cls.surfaceid_map = {index: face.tolist() for index, face in enumerate(faces)}

    def initialize(self, nodes, *args, **kwargs):
        self._pre_load_gaussian(nodes)
        (self._indices_force, self._indices_matrix, self._index_matrix_coalesce) = (
            torch.ops.torchfea.cell_indices(self._elems)
        )

    def _pre_load_gaussian(self, nodes):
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

    @staticmethod
    def _shape_function_derivative(shape_function, ind):
        return torch.ops.torchfea.cell_derivative(shape_function, 3, ind)

    def _get_interpolation_coordinates(self, nodes):
        return torch.ops.torchfea.cell_basis(nodes, self.shape_function[0].shape[-1])

    def get_gaussian_points(self, nodes):
        local = self.gaussian_coordinates.to(nodes)
        basis = self._get_interpolation_coordinates(local)
        return torch.einsum(
            "gm,am,eai->gei",
            basis,
            self.shape_function[0].to(nodes),
            nodes[self._elems],
        )

    def get_deformation_gradient(self, U):
        return torch.ops.torchfea.deformation_gradient(
            U, self._elems, self.shape_function_d1_gaussian
        )

    def get_mass_matrix(self, rotation_matrix=None):
        values = torch.ops.torchfea.solid_mass(
            self.shape_function_d0_gaussian,
            self.gaussian_weight,
            self.density,
            self._index_matrix_coalesce,
            self._indices_matrix.shape[1],
            rotation_matrix,
        )
        return self._indices_matrix, values

    def _get_EpdUe_EpdUe2(self, U, if_onlyforce=False):
        stress, tangent = self.components_Solid(U)
        result = torch.ops.torchfea.solid_response(
            stress, tangent, self.shape_function_d1_gaussian, self._dNW, if_onlyforce
        )
        return result[0] if if_onlyforce else tuple(result)

    def get_potential_energy_density(self, U: torch.Tensor):
        """
        Calculate the potential energy density at Gaussian points for the element.

        Args:
            U: [num_nodes, 3], the nodal displacements

        Returns:
            torch.Tensor: [num_gaussian, num_elem], potential energy density at each Gaussian point
        """
        F = self.get_deformation_gradient(U=U)
        W = torch.zeros(
            [self._num_gaussian, self._elems.shape[0]], device=F.device, dtype=F.dtype
        )
        for mat_now, element_indices in self._iter_material_contributions():
            if element_indices is None:
                W = W + mat_now.strain_energy_density_C3(F=F)
                continue
            indices = torch.as_tensor(
                element_indices, dtype=torch.long, device=F.device
            )
            contribution = mat_now.strain_energy_density_C3(F=F[:, indices])
            W = W + torch.zeros_like(W).index_copy(1, indices, contribution)
        return W

    def potential_Energy(
        self, RGC: torch.Tensor, rotation_matrix: torch.Tensor | None = None
    ):
        U = RGC
        if rotation_matrix is not None:
            U = torch.einsum("ij,aj->ai", rotation_matrix.T, U)
        W = self.get_potential_energy_density(U=U)
        Ea = torch.einsum("ge,ge->", W, self.gaussian_weight)
        return Ea

    def structural_Force(
        self,
        RGC: torch.Tensor,
        rotation_matrix: torch.Tensor | None = None,
        if_onlyforce: bool = False,
    ):
        U = RGC
        if rotation_matrix is not None:
            U = torch.einsum("ij,aj->ai", rotation_matrix.T, U)
        result = self._get_EpdUe_EpdUe2(U=U, if_onlyforce=if_onlyforce)
        if if_onlyforce:
            Relement = result
            if rotation_matrix is not None:
                Relement = torch.einsum("mj,aje->ame", rotation_matrix, Relement)
            return (self._indices_force, Relement.flatten())
        if rotation_matrix is not None:
            Relement = torch.einsum("mj,aje->ame", rotation_matrix, result[0])
            Ka_element = torch.einsum(
                "mj,ajbke,nk->ambne", rotation_matrix, result[1], rotation_matrix
            )
        else:
            Relement = result[0]
            Ka_element = result[1]
        values = torch.zeros([self._indices_matrix.shape[1]]).scatter_add(
            0, self._index_matrix_coalesce, Ka_element.flatten()
        )
        return (self._indices_force, Relement.flatten(), self._indices_matrix, values)

    def components_Solid(self, U: torch.Tensor):
        F = self.get_deformation_gradient(U=U)
        invF = F.inverse()
        J = F.det()
        Jneg = J ** (-2 / 3)
        I1 = (F**2).sum([-1, -2]) * Jneg
        s = torch.zeros_like(F)
        C = torch.zeros(
            [s.shape[0], s.shape[1], 3, 3, 3, 3], device=F.device, dtype=F.dtype
        )
        for mat_now, element_indices in self._iter_material_contributions():
            if element_indices is None:
                s_now, C_now = mat_now.material_Constitutive_C3(
                    F=F, J=J, Jneg=Jneg, invF=invF, I1=I1
                )
                s = s + s_now
                C = C + C_now
                continue
            indices = torch.as_tensor(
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

    def get_volumn(self, U: torch.Tensor = None):
        if U is None:
            return self.gaussian_weight.sum()
        else:
            F = self.get_deformation_gradient(U=U)
            J = F.det()
            return (self.gaussian_weight * J).sum()

    def set_required_DoFs(self, RGC_remain_index: np.ndarray) -> np.ndarray:
        """
        Modify the RGC_remain_index
        """
        RGC_remain_index[self._elems.unique().cpu().numpy()] = True
        return RGC_remain_index

    def extract_boundary_surface_set(self) -> list[tuple[torch.Tensor, int]]:
        """Extract boundary face groups from tet connectivity.

        Returns a list of (element_tags, face_index) tuples for each
        tetrahedron face that lies on the exterior boundary.
        """
        face_defs = self.surfaceid_map
        num_surfaces = self.num_surfaces
        surface_counter: dict[tuple[int], int] = {}
        for sfidx in range(num_surfaces):
            face_nodes = self._elems[:, face_defs[sfidx]]
            for face in face_nodes:
                sorted_face = tuple(sorted(face.cpu().numpy()))
                surface_counter[sorted_face] = surface_counter.get(sorted_face, 0) + 1
        surface_sets: list[tuple[torch.Tensor, int]] = []
        for sfidx in range(num_surfaces):
            face_nodes = self._elems[:, face_defs[sfidx]]
            surf_now = []
            for elemidx, face in enumerate(face_nodes):
                sorted_face = tuple(sorted(face.cpu().numpy()))
                if surface_counter[sorted_face] == 1:
                    surf_now.append(elemidx)
            if len(surf_now) > 0:
                surface_sets.append((np.array(surf_now, dtype=np.int64), sfidx))
        return surface_sets

    def extract_surface(self, surface_ind: int, elems_ind: torch.Tensor):
        index_now = np.where(np.isin(self._elems_index.cpu().numpy(), elems_ind))[0]
        if index_now.shape[0] == 0:
            return []
        if surface_ind in self.surfaceid_map:
            face_elems = self._elems[index_now][:, self.surfaceid_map[surface_ind]]
            return [initialize_surfaces(face_elems)]
        else:
            raise ValueError(f"Surface index {surface_ind} not found in surfaceid_map.")
