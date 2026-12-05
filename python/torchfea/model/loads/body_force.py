from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from ..elements.dimension3 import Element_3D
from .base import ContinuousLoad

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly
    from torchfea.model.part import Instance


class BodyForce(ContinuousLoad):
    """
    Integrate a force density over a solid element block.

    Attributes:
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
        force_density: Body force per unit reference volume.
        _element_name: Name identifying the loaded element block.
        _instance_name: Name of the instance owning the loaded region.
        _pdU_indices: Indices for scattering the load potential derivative into the global force.
        _pdU_values: Contributions of the load potential derivative to the global force.
        _element: Element block on which the volume load acts.
        _instance_RGC_index: Position of the instance in the redundant coordinate fields.
        _parameters: Parameters consumed by the native kernel in declaration order.
    """

    _serialized_attributes_exclude: ClassVar[list[str]] = [
        "_element",
        "_pdU_indices",
        "_pdU_values",
        "_instance_RGC_index",
    ]

    def __init__(
        self,
        instance_name: str,
        element_name: str,
        force_density: list[float] | torch.Tensor | None = None,
    ) -> None:
        """
        Initialize the body force load.

        Args:
            instance_name: Name of the placed part in the assembly.
            element_name: Name under which the element block is registered.
            force_density: The body force density vector [fx, fy, fz]. (unit: force
                per unit volume)
        """
        super().__init__()
        self.force_density = (
            [0.0, 0.0, -9.81e-6] if force_density is None else force_density
        )

        self._element_name: str = element_name

        self._instance_name: str = instance_name

        self._pdU_indices: torch.Tensor
        self._pdU_values: torch.Tensor

        self._element: Element_3D

        self._instance_RGC_index: int

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)

        # Collect all element sets and their elements
        self._element = assembly.get_instance(self._instance_name).elems[
            self._element_name
        ]

        instance: Instance = assembly.get_instance(self._instance_name)

        self._pdU_indices = (
            torch.stack(
                [
                    self._element._elems * 3,
                    self._element._elems * 3 + 1,
                    self._element._elems * 3 + 2,
                ],
                dim=-1,
            )
            .to(instance.nodes.device)
            .to(torch.int64)
            + instance._index_start
        )
        self._pdU_values = torch.einsum(
            "i, ge, gea->eai",
            self.force_density,
            self._element.gaussian_weight,
            self._element.shape_function_d0_gaussian,
        ).flatten()
        self._instance_RGC_index = instance._RGC_index

    @property
    def force_density(self) -> torch.Tensor:
        """
        Get the body force density vector.

        Returns:
            Body force density vector.
        """
        return self._parameters

    @force_density.setter
    def force_density(self, value: list[float] | torch.Tensor) -> None:
        """
        Set the body force density vector.

        Args:
            value: Value to store or convert.
        """
        self._parameters: torch.Tensor = torch.as_tensor(
            value, dtype=torch.float64, device="cpu"
        )

    def _get_stiffness(
        self,
        RGC: list[torch.Tensor],
        if_onlyforce: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """
        Get the body force vector. Body forces don't contribute to stiffness matrix.

        Args:
            RGC: Current configuration.
            if_onlyforce: Whether to omit assembly of the tangent matrix.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.

        Returns:
            (F_indices, F_values, K_indices, K_values) - F_indices: Indices for
            force vector - F_values: Force values distributed from elements to nodes
            - K_indices: Empty tensor (body forces don't affect stiffness) -
            K_values: Empty tensor (body forces don't affect stiffness)
        """
        # Current node positions for volume calculation

        if if_onlyforce:
            return (self._pdU_indices.flatten(), self._pdU_values)

        return (
            self._pdU_indices.flatten(),
            self._pdU_values,
            torch.zeros([2, 0], dtype=torch.int64, device=self._pdU_values.device),
            torch.zeros([0], device=self._pdU_values.device),
        )

    def _get_potential_energy(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        """
        Get the body force potential energy: U = -∫(f·r)dV

        Args:
            RGC (list[torch.Tensor]): Current configuration.

        Returns:
            torch.Tensor: Body force potential energy.
        """
        # Current node positions
        U: torch.Tensor = (
            RGC[self._instance_RGC_index]
            + self._assembly.get_instance(self._instance_name).nodes
        )
        elems: Element_3D = self._element
        displacement_gaussian: torch.Tensor = torch.zeros(
            elems._num_gaussian, elems._elems.shape[0], 3
        )
        for i in range(elems.num_nodes_per_elem):
            displacement_gaussian = displacement_gaussian + torch.einsum(
                "ge, ei->gei",
                elems.shape_function_d0_gaussian[:, :, i],
                U[elems._elems[:, i]],
            )

        potential_energy: torch.Tensor = torch.einsum(
            "gei, i, ge->",
            displacement_gaussian,
            self.force_density,
            elems.gaussian_weight,
        )

        return potential_energy

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Mark degrees of freedom that are affected by body forces.

        Args:
            RGC_remain_index (list[np.ndarray]): Current DOF activation flags.

        Returns:
            list[np.ndarray]: Updated DOF activation flags.
        """
        # Body forces affect nodes that belong to elements with volume
        RGC_remain_index[0][self._element._elems.flatten().cpu()] = True
        return RGC_remain_index
