from __future__ import annotations

import torch

from torchfea import _native

from .base import BaseLoad


class _Spring(BaseLoad, archive=False):
    """Exposes the common axial spring properties."""

    __slots__ = ()

    @property
    def k(self) -> torch.Tensor:
        """Return the axial spring stiffness."""
        return self.parameters[0]

    @k.setter
    def k(self, value: float | torch.Tensor) -> None:
        """Replace the stiffness while retaining tensor gradients."""
        parameters = self.parameters
        stiffness = torch.as_tensor(value, dtype=parameters.dtype, device=parameters.device)
        self.parameters = torch.cat((stiffness.reshape(1), parameters[1:]))

    @property
    def rest_length(self) -> torch.Tensor:
        """Return the prescribed rest length, with a negative value indicating the geometric default."""
        return self.parameters[1]

    @rest_length.setter
    def rest_length(self, value: float | torch.Tensor | None) -> None:
        """Set the prescribed length or use the undeformed endpoint separation."""
        parameters = self.parameters
        length = torch.as_tensor(
            -1.0 if value is None else value,
            dtype=parameters.dtype,
            device=parameters.device,
        )
        self.parameters = torch.cat((parameters[:1], length.reshape(1), parameters[2:]))


class Spring_RP_RP(_Spring):
    """Connects two movable reference points with an axial spring."""

    __slots__ = ()

    def __init__(
        self,
        rp_name1: str,
        rp_name2: str,
        k: float | torch.Tensor,
        rest_length: float | torch.Tensor | None = None,
    ) -> None:
        """Select the two reference points and prescribe the axial properties.

        Args:
            rp_name1: First reference-point name.
            rp_name2: Second reference-point name.
            k: Axial spring stiffness.
            rest_length: Rest length, or None to use the undeformed separation.
        """
        _native.spring_rp_rp_init(
            self._definition_fields, rp_name1, rp_name2, k, rest_length
        )


class Spring_RP_Point(_Spring):
    """Connects a movable reference point to a fixed Cartesian anchor."""

    __slots__ = ()

    def __init__(
        self,
        rp_name: str,
        point: list[float] | torch.Tensor,
        k: float | torch.Tensor,
        rest_length: float | torch.Tensor | None = None,
    ) -> None:
        """Select the reference point and anchor and prescribe the axial properties.

        Args:
            rp_name: Movable reference-point name.
            point: Cartesian coordinates of the fixed endpoint.
            k: Axial spring stiffness.
            rest_length: Rest length, or None to use the undeformed separation.
        """
        _native.spring_rp_point_init(
            self._definition_fields, rp_name, point, k, rest_length
        )

    @property
    def point(self) -> torch.Tensor:
        """Return the fixed anchor coordinates."""
        return self.parameters[2:]

    @point.setter
    def point(self, value: list[float] | torch.Tensor) -> None:
        """Move the fixed anchor while retaining tensor gradients."""
        parameters = self.parameters
        point = torch.as_tensor(value, dtype=parameters.dtype, device=parameters.device)
        self.parameters = torch.cat((parameters[:2], point.reshape(3)))
