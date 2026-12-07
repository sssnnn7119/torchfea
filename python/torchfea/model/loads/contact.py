"""Bindings for the Gaussian-pair penalty contact loads."""

from __future__ import annotations

import torch

from .base import BaseLoad


def _parameter(index: int) -> property:
    """Expose one prescribed contact coefficient from the native parameter tensor."""

    def get(self: ContactBase) -> torch.Tensor:
        """Return the current coefficient."""
        return self.parameters[index]

    def set(self: ContactBase, value: float | torch.Tensor) -> None:
        """Replace the coefficient while retaining tensor gradients."""
        parameters = self.parameters
        coefficient = torch.as_tensor(value, dtype=parameters.dtype, device=parameters.device)
        self.parameters = torch.cat((parameters[:index], coefficient.reshape(1), parameters[index + 1 :]))

    return property(get, set)


def _field(name: str) -> property:
    """Expose a named contact definition field."""

    def get(self: ContactBase) -> str | float | int:
        """Return the current selection or integration setting."""
        return self._definition_fields.get(name)

    def set(self: ContactBase, value: str | float | int) -> None:
        """Replace the named selection or integration setting."""
        self._definition_fields.set(name, value)

    return property(get, set)


class ContactBase(BaseLoad):
    """Stores the contact penalty parameters and integration settings."""

    __slots__ = ()
    penalty_distance_f = _parameter(0)
    penalty_factor_f = _parameter(1)
    penalty_start_g = _parameter(2)
    penalty_end_g = _parameter(3)
    penalty_threshold_h = _parameter(4)
    penalty_ratio_h = _parameter(5)
    mesh_size = _field("mesh_size")
    pair_batch_size = _field("pair_batch_size")

    def __init__(
        self,
        penalty_distance_f: float = 1e-5,
        penalty_factor_f: float = 40.0,
        penalty_start_g: float = -0.8,
        penalty_end_g: float = -0.85,
        penalty_threshold_h: float = 1.5,
        penalty_ratio_h: float = 0.9,
        mesh_size: float = 1.0,
        pair_batch_size: int = 256,
    ) -> None:
        """Prescribe the penalty coefficients and the search and integration limits."""
        if not isinstance(pair_batch_size, int) or pair_batch_size < 1:
            raise ValueError("pair_batch_size must be a positive integer")
        super().__init__()
        values = (penalty_distance_f, penalty_factor_f, penalty_start_g,
                  penalty_end_g, penalty_threshold_h, penalty_ratio_h)
        self.parameters = torch.stack(
            [torch.as_tensor(value, dtype=torch.float64, device="cpu").reshape(()) for value in values]
        )
        self.mesh_size = float(mesh_size)
        self.pair_batch_size = pair_batch_size


class Contact(ContactBase):
    """Applies penalty contact between two named surfaces."""

    __slots__ = ()
    instance_name1 = _field("instance_name1")
    instance_name2 = _field("instance_name2")
    surface_name1 = _field("surface_name1")
    surface_name2 = _field("surface_name2")

    def __init__(
        self,
        instance_name1: str,
        instance_name2: str,
        surface_name1: str,
        surface_name2: str,
        penalty_distance_f: float = 1e-5,
        penalty_factor_f: float = 40.0,
        penalty_start_g: float = -0.4,
        penalty_end_g: float = -0.85,
        penalty_threshold_h: float = 1.5,
        penalty_ratio_h: float = 0.9,
        mesh_size: float = 1.0,
        pair_batch_size: int = 256,
    ) -> None:
        """Select both contact surfaces and prescribe the penalty parameters."""
        super().__init__(penalty_distance_f, penalty_factor_f, penalty_start_g, penalty_end_g,
                         penalty_threshold_h, penalty_ratio_h, mesh_size, pair_batch_size)
        self.instance_name1 = instance_name1
        self.instance_name2 = instance_name2
        self.surface_name1 = surface_name1
        self.surface_name2 = surface_name2


class ContactSelf(ContactBase):
    """Applies contact within one surface with initial-configuration normal exclusion."""

    __slots__ = ()
    instance_name = _field("instance_name")
    surface_name = _field("surface_name")
    _ignore_min_normal = _field("_ignore_min_normal")
    _ignore_max_normal = _field("_ignore_max_normal")
    _initial_detact_ratio = _field("_initial_detact_ratio")

    def __init__(
        self,
        instance_name: str,
        surface_name: str,
        ignore_min_normal: float = 0.5,
        ignore_max_normal: float = 1.5,
        initial_detact_ratio: float = 1.5,
        penalty_distance_f: float = 1e-5,
        penalty_factor_f: float = 40.0,
        penalty_start_g: float = -0.8,
        penalty_end_g: float = -0.85,
        penalty_threshold_h: float = 1.5,
        penalty_ratio_h: float = 0.9,
        mesh_size: float = 1.0,
        pair_batch_size: int = 256,
    ) -> None:
        """Select the surface and initial normal exclusion conditions."""
        super().__init__(penalty_distance_f, penalty_factor_f, penalty_start_g, penalty_end_g,
                         penalty_threshold_h, penalty_ratio_h, mesh_size, pair_batch_size)
        self.instance_name = instance_name
        self.surface_name = surface_name
        self._ignore_min_normal = float(ignore_min_normal)
        self._ignore_max_normal = float(ignore_max_normal)
        self._initial_detact_ratio = float(initial_detact_ratio)
