from __future__ import annotations

import torch

from torchfea import _native

from ..obj_base import BaseObj


class BaseLoad(BaseObj):
    """Expose the prescribed parameters of a native load."""

    __slots__ = ()

    def __init__(self) -> None:
        """Create an empty native load definition."""
        _native.base_load_init(self._definition_fields)

    @property
    def parameters(self) -> torch.Tensor:
        """Read the current load magnitude or components.

        Returns:
            CPU tensor containing a scalar pressure or a three-component vector.
        """
        return _native.base_load_get_parameters(self._definition_fields)

    @parameters.setter
    def parameters(self, value: float | list[float] | torch.Tensor) -> None:
        """Set the prescribed load while preserving tensor gradients.

        Args:
            value: Scalar pressure, body force density, concentrated force or moment.
        """
        _native.base_load_set_parameters(self._definition_fields, value)


class ContinuousLoad(BaseLoad):
    """Load whose prescribed value can be scaled by the native continuation solver."""

    __slots__ = ()

    def __init__(self) -> None:
        """Create an empty native continuous load definition."""
        _native.continuous_load_init(self._definition_fields)


ContinuationLoad = ContinuousLoad
