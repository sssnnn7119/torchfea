from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..assembly import Assembly


class Pressure:
    def __init__(
        self, instance_name: str, surface_set: str, pressure: float | torch.Tensor
    ):
        """Describes a follower pressure on a named surface."""
        self.instance_name = instance_name
        self.surface_set = surface_set
        self._assembly: Assembly | None = None
        self._index: int | None = None
        self.pressure = pressure

    @property
    def pressure(self) -> torch.Tensor:
        """Returns the pressure scalar, preserving its PyTorch graph."""
        if self._assembly is None or self._index is None:
            return self._value
        return self._assembly._pressure(self._index)

    @pressure.setter
    def pressure(self, value: float | torch.Tensor) -> None:
        """Updates the registered C load and retains the scalar for differentiation."""
        scalar = torch.as_tensor(value, dtype=torch.float64, device="cpu").reshape(())
        if self._assembly is None or self._index is None:
            self._value = scalar
        else:
            self._assembly._set_pressure(self._index, scalar)
