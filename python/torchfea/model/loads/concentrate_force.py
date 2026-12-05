from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from .base import ContinuousLoad

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class Concentrate_Force(ContinuousLoad):
    """
    Apply a concentrated force to the translational degrees of freedom of a reference point.

    Attributes:
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
        rp_name: Assembly name of the reference point.
        rp_index: Index of the associated reference point.
        force: Applied force components along the global axes.
        _parameters: Parameters consumed by the native kernel in declaration order.
        _indices_force: Degree-of-freedom indices for scattering local force
            entries.
    """

    _serialized_attributes_exclude: ClassVar[list[str]] = ["rp_index"]

    def __init__(self, rp_name: str, force: list[float]) -> None:
        """
        Initialize Concentrate Force with the supplied configuration.

        Args:
            rp_name: Assembly name of the reference point.
            force: Applied force components along the global axes.
        """
        super().__init__()
        self.rp_name: str = rp_name
        self.rp_index: int = None
        self.force = force

    @property
    def force(self) -> torch.Tensor:
        """
        Return applied force components along the global axes.

        Returns:
            Force.
        """
        return self._parameters

    @force.setter
    def force(self, value: list[float] | torch.Tensor) -> None:
        """
        Set applied force components along the global axes.

        Args:
            value: Applied force components along the global axes.
        """
        self._parameters: torch.Tensor = torch.as_tensor(
            value, dtype=torch.float64, device="cpu"
        )

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        self.rp_index = assembly.get_reference_point(self.rp_name)._RGC_index
        self._indices_force: torch.Tensor = torch.arange(
            assembly._RGC_list_indexStart[self.rp_index],
            assembly._RGC_list_indexStart[self.rp_index] + 3,
        )

    def _get_stiffness(
        self,
        RGC: list[torch.Tensor],
        if_onlyforce: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """
        Assemble the indexed load force and optional analytic tangent.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            if_onlyforce: Whether to omit assembly of the tangent matrix.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.

        Returns:
            Force indices and entries, followed by tangent indices and entries when
            requested.
        """
        if if_onlyforce:
            return self._indices_force, self.force

        return (
            self._indices_force,
            self.force,
            torch.zeros([2, 0], dtype=torch.int),
            torch.zeros([0]),
        )

    def _get_potential_energy(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        """
        Compute the contribution of this load to the external potential.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            External load potential at the supplied state.
        """
        if type(self.force) == list:
            self.force = torch.tensor(self.force)
        return (self.force * RGC[self.rp_index][:3]).sum()

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Modify the RGC_remain_index

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        RGC_remain_index[self.rp_index][:3] = True
        return RGC_remain_index
