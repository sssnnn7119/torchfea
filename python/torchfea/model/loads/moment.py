from __future__ import annotations

import torch

from torchfea import _native

from .base import ContinuousLoad


class Moment(ContinuousLoad):
    """Apply a three-component moment to a reference point."""

    __slots__ = ()

    def __init__(self, rp_name: str, moment: list[float] | torch.Tensor) -> None:
        """
        Initialize Moment with the supplied configuration.

        Args:
            rp_name: Assembly name of the reference point.
            moment: Applied moment components about the global axes.
        """
        _native.moment_init(self._definition_fields, rp_name, moment)
