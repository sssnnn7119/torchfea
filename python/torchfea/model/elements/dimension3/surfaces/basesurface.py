"""Isoparametric face interpolation and quadrature."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from torchfea import _capi, _records

if TYPE_CHECKING:
    from torchfea.model.part import Part


class BaseSurface:
    """
    Evaluate geometry and shape functions on an oriented element face.

    Attributes:
        _subclasses: Registered implementations keyed by their class names.
        _elems: The element connectivity. Shape: [num_elements, num_nodes_per_elem]
        shape_function_gaussian: Shape functions and derivatives evaluated at the quadrature points.
        _part: The Part object that this surface belongs to.
        gaussian_weight: Integration weights including the reference geometry
            factor.
        num_nodes_per_elem: The number of nodes per element for surface elements.
        _num_gaussian: Number of integration points per cell.
        shape_function: Polynomial coefficients for the reference interpolation.
        det_Jacobian: Surface or volume measure induced by the geometry map.
    """

    _elems: torch.Tensor
    gaussian_weight: torch.Tensor
    shape_function_gaussian: list[torch.Tensor]

    _subclasses: ClassVar[dict[str, type[BaseSurface]]] = {}

    def __init_subclass__(cls) -> None:
        """Register subclasses in the class registry for factory method."""
        cls._subclasses[cls.__name__] = cls

    def __init__(self, elems: np.ndarray | torch.Tensor) -> None:
        """
        Initialize Base Surface with the supplied configuration.

        Args:
            elems: Zero-based element connectivity in node order.
        """
        self._elems = torch.as_tensor(elems, device="cpu")
        self.shape_function_gaussian = []

    def initialize(self, part: Part) -> None:
        """
        Initialize the surface element with the Part object.

        Args:
            part: Part definition providing local geometry and element blocks.
        """
        _records.initialize_surface(self, part)

    def evaluate_shape_functions(
        self, local_coordinates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate N, dN and d2N at arbitrary local coordinates analytically.

        Args:
            local_coordinates: Coordinates in the reference cell.

        Returns:
            N, dN and d2N at arbitrary local coordinates analytically.
        """
        if local_coordinates.shape[-1] != 2:
            raise ValueError("Surface local coordinates must have two components.")
        coefficients: list[torch.Tensor] = _capi.cell_coefficients(
            self.shape_function[0].to(local_coordinates), 2
        )
        return _capi.cell_interpolate(local_coordinates, coefficients)

    def gaussian_points_position(self, nodes: torch.Tensor) -> torch.Tensor:
        """
        Get the positions of the Gaussian points on the surface.

        Args:
            nodes: Nodal coordinates in connectivity order.

        Returns:
            Positions of the Gaussian points on the surface.
        """
        return _capi.quadrature_positions(
            nodes, self._elems, self.shape_function_gaussian[0]
        )

    def get_gaussian_normal(self, nodes: torch.Tensor) -> torch.Tensor:
        """
        Get the normals of the Gaussian points on the surface.

        Args:
            nodes: Nodal coordinates in connectivity order.

        Returns:
            Normals of the Gaussian points on the surface.
        """
        return _capi.surface_normal(nodes, self._elems, self.shape_function_gaussian[1])

    @property
    def surf_elems_circ(self) -> torch.Tensor:
        """
        Get the circular elements of the surface.

        This property should be overridden in subclasses if needed.

        Returns:
            Circular elements of the surface.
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
