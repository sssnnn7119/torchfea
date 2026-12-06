from __future__ import annotations

import torch

from torchfea import _native

from .base import ContinuousLoad


class Concentrate_Force(ContinuousLoad):
    """Apply a three-component force to a reference point."""

    __slots__ = ()

    def __init__(self, rp_name: str, force: list[float] | torch.Tensor) -> None:
        """
        Initialize Concentrate Force with the supplied configuration.

        Args:
            rp_name: Assembly name of the reference point.
            force: Applied force components along the global axes.
        """
        _native.concentrate_force_init(self._definition_fields, rp_name, force)
