from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from torchfea import _capi, _records

from ..elements.dimension3 import Element_3D
from .base import ContinuousLoad

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class BodyForce(ContinuousLoad):
    """
    Integrate a force density over a solid element block.

    Attributes:
        force_density: Body force per unit reference volume.
        _element_name: Name identifying the loaded element block.
        _instance_name: Name of the instance owning the loaded region.
        _pdU_indices: Indices for scattering the load potential derivative into the global force.
        _pdU_values: Contributions of the load potential derivative to the global force.
        _element: Element block on which the volume load acts.
        _instance_RGC_index: Position of the instance in the redundant coordinate fields.
        _parameters: Parameters consumed by the native kernel in declaration order.
    """

    @property
    def _instance_name(self) -> str:
        """Return the native instance_name value.

        Returns:
            Name of the instance owning the loaded region.
        """
        return _capi.body_force_get_instance_name(self._definition_fields)

    @_instance_name.setter
    def _instance_name(self, value: str) -> None:
        """Update the native instance_name value.

        Args:
            value: Name of the instance owning the loaded region.
        """
        _capi.body_force_set_instance_name(self._definition_fields, value)

    @property
    def _element_name(self) -> str:
        """Return the native element_name value.

        Returns:
            Name identifying the loaded element block.
        """
        return _capi.body_force_get_element_name(self._definition_fields)

    @_element_name.setter
    def _element_name(self, value: str) -> None:
        """Update the native element_name value.

        Args:
            value: Name identifying the loaded element block.
        """
        _capi.body_force_set_element_name(self._definition_fields, value)

    @property
    def _pdU_indices(self) -> torch.Tensor:
        """Return the native pdU_indices value.

        Returns:
            PdU indices.
        """
        return _capi.body_force_get_pd_u_indices(self._definition_fields)

    @_pdU_indices.setter
    def _pdU_indices(self, value: torch.Tensor) -> None:
        """Update the native pdU_indices value.

        Args:
            value: PdU indices.
        """
        _capi.body_force_set_pd_u_indices(self._definition_fields, value)

    @property
    def _pdU_values(self) -> torch.Tensor:
        """Return the native pdU_values value.

        Returns:
            PdU values.
        """
        return _capi.body_force_get_pd_u_values(self._definition_fields)

    @_pdU_values.setter
    def _pdU_values(self, value: torch.Tensor) -> None:
        """Update the native pdU_values value.

        Args:
            value: PdU values.
        """
        _capi.body_force_set_pd_u_values(self._definition_fields, value)

    @property
    def _instance_RGC_index(self) -> int:
        """Return the native instance_RGC_index value.

        Returns:
            Position of the instance in the redundant coordinate fields.
        """
        return _capi.body_force_get_instance_rgc_index(self._definition_fields)

    @_instance_RGC_index.setter
    def _instance_RGC_index(self, value: int) -> None:
        """Update the native instance_RGC_index value.

        Args:
            value: Position of the instance in the redundant coordinate fields.
        """
        _capi.body_force_set_instance_rgc_index(self._definition_fields, value)

    @property
    def _element(self) -> Element_3D | None:
        """Resolve the element from the native definition."""
        fields = _capi.body_force_get_element(self._definition_fields)
        return self._wrap_fields(fields) if fields is not None else None

    @_element.setter
    def _element(self, value: Element_3D | None) -> None:
        """Bind the element to its native owner.

        Args:
            value: Child wrapper or None to clear the field.
        """
        _capi.body_force_set_element(
            self._definition_fields, None if value is None else value._definition_fields
        )
        self._child_wrappers[_capi.body_force_get_element] = value

    _uses_native_response: ClassVar[bool] = True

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
        _capi.body_force_init(
            self._definition_fields, instance_name, element_name, force_density
        )

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        _capi.initialize_load_definition(self._definition_fields, assembly._definition)

    @property
    def force_density(self) -> torch.Tensor:
        """
        Get the body force density vector.

        Returns:
            Body force density vector.
        """
        return _capi.body_force_get_force_density(self._definition_fields)

    @force_density.setter
    def force_density(self, value: list[float] | torch.Tensor) -> None:
        """
        Set the body force density vector.

        Args:
            value: Value to store or convert.
        """
        _capi.body_force_set_force_density(self._definition_fields, value)

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Mark degrees of freedom that are affected by body forces.

        Args:
            RGC_remain_index (list[np.ndarray]): Current DOF activation flags.

        Returns:
            list[np.ndarray]: Updated DOF activation flags.
        """
        return _records.modify_masks(self._definition_fields, RGC_remain_index)
