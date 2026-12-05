from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import torch

from .base import ContinuousLoad

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly
    from torchfea.model.elements.dimension3.surfaces.basesurface import BaseSurface
    from torchfea.model.part import Instance


class Pressure(ContinuousLoad):
    """
    Integrate pressure over an oriented surface of a placed instance.

    Attributes:
        _serialized_attributes: Attributes included in the serialized definition.
        instance_name: Name of the placed part in the assembly.
        surface_set: Name of the oriented surface set in the instance.
        pressure: Pressure applied in the oriented face-normal direction.
        _parameters: Parameters consumed by the native kernel in declaration order.
        _load_index: Index of the instance field on which the load acts.
        surface_element: Oriented integration cells belonging to the loaded surface.
    """

    _serialized_attributes: ClassVar[list[str]] = [
        "surface_set",
        "instance_name",
        "_parameters",
    ]

    def __init__(
        self, instance_name: str, surface_set: str, pressure: float | torch.Tensor
    ) -> None:
        """
        initialize the pressure load on Oriented integration cells belonging to the loaded surface.

        Args:
            instance_name: Name of the placed part in the assembly.
            surface_set: Name of the oriented surface set in the instance.
            pressure: Pressure applied in the oriented face-normal direction.
        """
        super().__init__()
        self.instance_name: str = instance_name
        self.surface_set: str = surface_set
        self.pressure = pressure

    @property
    def pressure(self) -> torch.Tensor:
        """
        Get the pressure value.

        Returns:
            Scalar pressure tensor on the CPU.
        """
        return self._parameters.reshape(())

    @pressure.setter
    def pressure(self, value: float | torch.Tensor) -> None:
        """
        Set the pressure value.

        Args:
            value: Pressure applied in the oriented face-normal direction.
        """
        self._parameters: torch.Tensor = torch.as_tensor(
            value, dtype=torch.float64, device="cpu"
        ).reshape(1)

    def initialize(self, assembly: Assembly) -> None:
        """
        Binds the pressure face tables and their instance coordinate offset.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        instance: Instance = assembly.get_instance(self.instance_name)
        self._load_index: int = instance._RGC_index
        self.surface_element: list[BaseSurface] = instance.surfaces.get_elements(
            self.surface_set
        )

    def _response(self, RGC: list[torch.Tensor], order: int) -> list[torch.Tensor]:
        """
        Integrate the surface pressure and the requested displacement derivatives.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            order: Highest requested derivative order, from energy through tangent.

        Returns:
            Energy, force or tangent entries according to the requested order.
        """
        instance: Instance = self._assembly.get_instance(self.instance_name)
        return torch.ops.torchfea.surface_pressure(
            instance.nodes + RGC[self._load_index],
            [surface._elems for surface in self.surface_element],
            self.pressure,
            instance._index_start,
            order,
        )

    def _get_stiffness(
        self,
        RGC: list[torch.Tensor],
        if_onlyforce: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        """
        Returns force and optional tangent in global redundant-coordinate indexing.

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
        return tuple(self._response(RGC, 1 if if_onlyforce else 2))

    def _get_potential_energy(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        """
        Returns the external work of the surface pressure.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            External load potential at the supplied state.
        """
        return self._response(RGC, 0)[0]
