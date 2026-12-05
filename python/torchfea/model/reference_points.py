from __future__ import annotations

from collections.abc import Sequence

import torch

from .obj_base import BaseObj


class ReferencePoint(BaseObj):
    """
    ReferencePoints class for handling reference points in a finite element analysis (FEA) framework.

    This class is used to manage the coordinates of reference points, which can be used for various purposes such as boundary conditions, loads, or other constraints in the FEA model.

    Attributes:
        node: Cartesian coordinates of the reference point.
        _RGC_requirements: Shape or size requested for this object's redundant
            coordinates.
    """

    def __init__(self, node: Sequence[float] | torch.Tensor | None = None) -> None:
        """
        Initialize the ReferencePoints class.


        Args:
            node: Cartesian coordinates of the reference point.
        """
        super().__init__()
        self.node: torch.Tensor | None = (
            None
            if node is None
            else torch.as_tensor(node, dtype=torch.float64, device="cpu")
        )
        self._RGC_requirements: int | list[int] = 6
