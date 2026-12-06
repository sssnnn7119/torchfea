from __future__ import annotations

from collections.abc import Sequence

import torch

from torchfea import _native

from .obj_base import _CoordinateObject


class ReferencePoint(_CoordinateObject):
    """
    ReferencePoints class for handling reference points in a finite element analysis (FEA) framework.

    This class is used to manage the coordinates of reference points, which can be used for various purposes such as boundary conditions, loads, or other constraints in the FEA model.

    Attributes:
        node: Cartesian coordinates of the reference point.
        _RGC_requirements: Shape or size requested for this object's redundant
            coordinates.
    """

    @property
    def node(self) -> torch.Tensor | None:
        """Return the reference position shared with the native assembly."""
        return _native.reference_point_get_node(self._definition_fields)

    @node.setter
    def node(self, value: Sequence[float] | torch.Tensor | None) -> None:
        """Set the undeformed reference position.

        Args:
            value: Three Cartesian coordinates on the public CPU device.
        """
        _native.reference_point_set_node(self._definition_fields, value)

    def __init__(self, node: Sequence[float] | torch.Tensor | None = None) -> None:
        """
        Initialize the ReferencePoints class.


        Args:
            node: Cartesian coordinates of the reference point.
        """
        _native.reference_point_init(self._definition_fields, node)
