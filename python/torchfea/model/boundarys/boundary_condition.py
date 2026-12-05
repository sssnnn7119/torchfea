from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from .base import BaseBoundary

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class Boundary_Condition(BaseBoundary):
    """
    Boundary condition (Dirichlet) for instances: fix selected DoFs on a set of nodes.

    Attributes:
        set_nodes_name: Name of the participating nodal set.
        instance_name: Name of the placed part in the assembly.
        indexDoF: Component indices for the constrained degrees of freedom.
        _constraint_index: Coordinate block to which the constraint applies.
        index_nodes: Local node indices affected by the condition.
    """

    def __init__(
        self,
        instance_name: str,
        set_nodes_name: str,
        indexDoF: list[int] | None = None,
    ) -> None:
        """
        Initialize Boundary Condition with the supplied configuration.

        Args:
            instance_name: Name of the placed part in the assembly.
            set_nodes_name: Name of the participating nodal set.
            indexDoF: Component indices for the constrained degrees of freedom.
        """
        super().__init__()
        self.set_nodes_name: str = set_nodes_name
        self.instance_name: str = instance_name
        self.indexDoF: list[int] = [0, 1, 2] if indexDoF is None else indexDoF
        self._constraint_index: int
        self.index_nodes: np.ndarray

    def __eq__(self, other: object) -> bool:
        """
        Compares the persistent boundary definition, including archived copies.

        Args:
            other: Object to compare with this instance.

        Returns:
            Whether the requested condition holds.
        """
        return (
            isinstance(other, type(self))
            and self.instance_name == other.instance_name
            and self.set_nodes_name == other.set_nodes_name
            and tuple(self.indexDoF) == tuple(other.indexDoF)
        )

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        self.index_nodes = self._assembly.get_instance(self.instance_name).set_nodes[
            self.set_nodes_name
        ]
        self._constraint_index = self._assembly.get_instance(
            self.instance_name
        )._RGC_index

    def modify_RGC(self, RGC: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Apply the boundary condition to the displacement vector

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Redundant coordinate fields after applying the constraint.
        """
        for i in self.indexDoF:
            RGC[self._constraint_index] = RGC[self._constraint_index].clone()
            RGC[self._constraint_index][self.index_nodes, i] = 0.0
        return RGC

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Modify the RGC_remain_index by deactivating constrained DoFs

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        for i in self.indexDoF:
            RGC_remain_index[self._constraint_index][self.index_nodes, i] = False
        return RGC_remain_index
