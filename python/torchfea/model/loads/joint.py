"""Bindings for penalty joints between two reference points."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .base import BaseLoad


class _PenaltyJoint(BaseLoad):
    """Stores the reference points, initial anchor and penalty stiffness."""

    __slots__ = ()

    def __init__(
        self,
        rp_name1: str,
        rp_name2: str,
        connection_point: Sequence[float] | torch.Tensor,
        k: float | torch.Tensor,
    ) -> None:
        """Prescribe the anchor and stiffness for two distinct reference points."""
        if rp_name1 == rp_name2:
            raise ValueError("A joint needs two different reference points.")
        super().__init__()
        self.rp_name1 = rp_name1
        self.rp_name2 = rp_name2
        point = torch.as_tensor(connection_point, dtype=torch.float64)
        stiffness = torch.as_tensor(k, dtype=torch.float64, device=point.device)
        if point.shape != (3,) or not point.isfinite().all():
            raise ValueError("connection_point must contain three finite global coordinates.")
        if stiffness.ndim != 0 or not stiffness.isfinite() or stiffness <= 0:
            raise ValueError("k must be finite and positive.")
        self._definition_fields.set("_parameter_storage", torch.cat((stiffness.reshape(1), point)))

    @property
    def rp_name1(self) -> str:
        """Return the registered name of the first reference point."""
        return self._definition_fields.get("rp_name")

    @rp_name1.setter
    def rp_name1(self, value: str) -> None:
        """Select the first reference point by name."""
        self._definition_fields.set("rp_name", value)

    @property
    def rp_name2(self) -> str:
        """Return the registered name of the second reference point."""
        return self._definition_fields.get("rp_name2")

    @rp_name2.setter
    def rp_name2(self, value: str) -> None:
        """Select the second reference point by name."""
        self._definition_fields.set("rp_name2", value)

    @property
    def k(self) -> torch.Tensor:
        """Return the current penalty stiffness."""
        return self.parameters[0]

    @k.setter
    def k(self, value: float | torch.Tensor) -> None:
        """Replace the positive penalty stiffness while retaining gradients."""
        parameters = self.parameters
        k = torch.as_tensor(value, dtype=parameters.dtype, device=parameters.device)
        if k.ndim != 0 or not k.isfinite() or k <= 0:
            raise ValueError("k must be finite and positive.")
        self.parameters = torch.cat((k.reshape(1), parameters[1:]))

    @property
    def connection_point(self) -> torch.Tensor:
        """Return the anchor in the undeformed global configuration."""
        return self.parameters[1:4]

    @connection_point.setter
    def connection_point(self, value: Sequence[float] | torch.Tensor) -> None:
        """Replace the three global anchor coordinates."""
        parameters = self.parameters
        point = torch.as_tensor(value, dtype=parameters.dtype, device=parameters.device)
        if point.shape != (3,) or not point.isfinite().all():
            raise ValueError("connection_point must contain three finite global coordinates.")
        self.parameters = torch.cat((parameters[:1], point, parameters[4:]))


class SingleDoFJoint(_PenaltyJoint):
    """Penalizes motion perpendicular to a single six-component free direction."""

    __slots__ = ()

    def __init__(
        self,
        rp_name1: str,
        rp_name2: str,
        connection_point: Sequence[float] | torch.Tensor,
        free_direction: Sequence[float] | torch.Tensor,
        k: float | torch.Tensor,
    ) -> None:
        """Prescribe the joint and its allowed translation and rotation direction."""
        super().__init__(rp_name1, rp_name2, connection_point, k)
        self.free_direction = free_direction

    @property
    def free_direction(self) -> torch.Tensor:
        """Return the six components of the allowed relative motion."""
        return self.parameters[4:10]

    @free_direction.setter
    def free_direction(self, value: Sequence[float] | torch.Tensor) -> None:
        """Replace the finite nonzero free direction."""
        parameters = self.parameters
        direction = torch.as_tensor(value, dtype=parameters.dtype, device=parameters.device)
        if direction.shape != (6,) or not direction.isfinite().all() or direction.norm() == 0:
            raise ValueError("free_direction must be a nonzero finite six-vector.")
        self.parameters = torch.cat((parameters[:4], direction))


class SphericalJoint(_PenaltyJoint):
    """Penalizes anchor translation while allowing relative rotation."""

    __slots__ = ()
