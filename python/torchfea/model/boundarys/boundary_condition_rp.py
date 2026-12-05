from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from .base import BaseBoundary

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class Boundary_Condition_RP(BaseBoundary):
    """
    Boundary condition for reference points (6 DoFs: UX, UY, UZ, RX, RY, RZ).

    Attributes:
        rp_name: Assembly name of the reference point.
        indexDoF: Component indices for the constrained degrees of freedom.
        _constraint_index: Coordinate block to which the constraint applies.
    """

    def __init__(
        self,
        rp_name: str,
        indexDoF: list[int] | None = None,
    ) -> None:
        """
        Initialize Boundary Condition RP with the supplied configuration.

        Args:
            rp_name: Assembly name of the reference point.
            indexDoF: Component indices for the constrained degrees of freedom.
        """
        super().__init__()
        self.rp_name: str = rp_name
        self.indexDoF: list[int] = [0, 1, 2, 3, 4, 5] if indexDoF is None else indexDoF
        self._constraint_index: int

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        self._constraint_index = self._assembly.get_reference_point(
            self.rp_name
        )._RGC_index

    def modify_RGC(self, RGC: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Apply the kinematic conditions to the redundant coordinate fields.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Redundant coordinate fields after applying the constraint.
        """
        for i in self.indexDoF:
            RGC[self._constraint_index] = RGC[self._constraint_index].clone()
            RGC[self._constraint_index][i] = 0.0
        return RGC

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Update the masks identifying independent degrees of freedom.

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        for i in self.indexDoF:
            RGC_remain_index[self._constraint_index][i] = False
        return RGC_remain_index
