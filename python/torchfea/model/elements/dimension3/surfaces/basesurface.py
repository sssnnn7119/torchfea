"""Isoparametric face interpolation and quadrature."""

import torch


class BaseSurface:
    _subclasses = {}

    def __init_subclass__(cls):
        cls._subclasses[cls.__name__] = cls

    def __init__(self, elems):
        self._elems = torch.as_tensor(elems, device="cpu")
        self.shape_function_gaussian = []

    def initialize(self, part):
        self._part = part
        coeff, local, self.gaussian_weight, faces = torch.ops.torchfea.cell_data(
            part.nodes, type(self).__name__
        )
        self.num_nodes_per_elem = coeff.shape[0]
        self._num_gaussian = len(local)
        self.shape_function = torch.ops.torchfea.cell_coefficients(coeff, 2)[:2]
        self._pre_load_gaussian(local, part.nodes)

    def _shape_function_derivative(self, shape_function, ind):
        return torch.ops.torchfea.cell_derivative(shape_function, 2, ind)

    def evaluate_shape_functions(self, local_coordinates):
        if local_coordinates.shape[-1] != 2:
            raise ValueError("Surface local coordinates must have two components.")
        coefficients = torch.ops.torchfea.cell_coefficients(
            self.shape_function[0].to(local_coordinates), 2
        )
        return torch.ops.torchfea.cell_interpolate(local_coordinates, coefficients)

    def _pre_load_gaussian(self, gauss_coordinates, nodes):
        values, gradients, _ = self.evaluate_shape_functions(gauss_coordinates)
        self.shape_function_gaussian = [values, gradients]
        tangents = torch.einsum("gma,eai->geim", gradients, nodes[self._elems])
        self.det_Jacobian = (tangents.transpose(-1, -2) @ tangents).det().sqrt()

    def gaussian_points_position(self, nodes):
        return torch.einsum(
            "ga,eai->gei", self.shape_function_gaussian[0], nodes[self._elems]
        )

    def get_gaussian_normal(self, nodes):
        return torch.ops.torchfea.surface_normal(
            nodes, self._elems, self.shape_function_gaussian[1]
        )

    @property
    def surf_elems_circ(self) -> torch.Tensor:
        """
        Get the circular elements of the surface.
        This property should be overridden in subclasses if needed.
        """
        return self._elems

    @property
    def trimesh(self) -> torch.Tensor:
        """
        Get the triangular mesh representation of the surface.
        This property should be overridden in subclasses if needed.

        Returns:
            torch.Tensor: The triangular mesh elements. size: [num_tri_elems, 3]
        """
        return self._elems
