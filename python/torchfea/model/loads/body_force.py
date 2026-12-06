from __future__ import annotations

import torch

from torchfea import _native

from .base import ContinuousLoad


class BodyForce(ContinuousLoad):
    """Apply a force density per unit reference volume to a solid element block."""

    __slots__ = ()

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
        _native.body_force_init(
            self._definition_fields, instance_name, element_name, force_density
        )
