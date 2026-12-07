from __future__ import annotations

import torch

from torchfea import _native

from .base import ContinuousLoad


class Penalty_DoF(ContinuousLoad):
    """Applies a quadratic penalty to one redundant coordinate."""

    __slots__ = ()

    def __init__(
        self,
        obj_name: str,
        s: int,
        target: float | torch.Tensor,
        k: float | torch.Tensor,
        obj_type: str = "auto",
    ) -> None:
        """Select the coordinate and prescribe its target value and stiffness.

        Args:
            obj_name: Name of the instance or reference point.
            s: Zero-based coordinate in the selected object's flattened RGC block.
            target: Prescribed displacement or rotation.
            k: Penalty stiffness.
            obj_type: Object namespace, or ``auto`` to resolve by name.
        """
        _native.penalty_dof_init(
            self._definition_fields, obj_name, s, target, k, obj_type
        )

    @property
    def k(self) -> torch.Tensor:
        """Return the current penalty stiffness."""
        return self.parameters[0]

    @k.setter
    def k(self, value: float | torch.Tensor) -> None:
        """Replace the stiffness while retaining tensor gradients."""
        parameters = self.parameters
        stiffness = torch.as_tensor(value, dtype=parameters.dtype, device=parameters.device)
        self.parameters = torch.stack((stiffness, parameters[1]))

    @property
    def target(self) -> torch.Tensor:
        """Return the current target displacement or rotation."""
        return self.parameters[1]

    @target.setter
    def target(self, value: float | torch.Tensor) -> None:
        """Replace the target while retaining tensor gradients."""
        parameters = self.parameters
        target = torch.as_tensor(value, dtype=parameters.dtype, device=parameters.device)
        self.parameters = torch.stack((parameters[0], target))
