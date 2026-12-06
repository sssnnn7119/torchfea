from __future__ import annotations

import torch

from torchfea import _native

from .base import ContinuousLoad


class Pressure(ContinuousLoad):
    """Apply a scalar pressure to an oriented instance surface."""

    __slots__ = ()

    def __init__(
        self, instance_name: str, surface_set: str, pressure: float | torch.Tensor
    ) -> None:
        """
        Initialize pressure on the selected surface.

        Args:
            instance_name: Name of the placed part in the assembly.
            surface_set: Name of the oriented surface set in the instance.
            pressure: Pressure applied in the oriented face-normal direction.
        """
        _native.pressure_init(
            self._definition_fields, instance_name, surface_set, pressure
        )
