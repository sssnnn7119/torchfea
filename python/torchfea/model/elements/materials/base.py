from __future__ import annotations

import torch

from torchfea import _native

from ...._binding import NativeBinding


class Materials_Base(NativeBinding):
    """Define strain-energy and constitutive response interfaces for solid materials."""

    @property
    def type(self) -> int:
        """Return the native type value.

        Returns:
            Type.
        """
        return _native.materials_base_get_type(self._definition_fields)

    @type.setter
    def type(self, value: int) -> None:
        """Update the native type value.

        Args:
            value: Type.
        """
        _native.materials_base_set_type(self._definition_fields, value)

    def material_Constitutive_C3(
        self,
        F: torch.Tensor,
        J: torch.Tensor,
        Jneg: torch.Tensor,
        invF: torch.Tensor,
        I1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate the first Piola stress convention and its analytic material tangent.

        Args:
            F: Deformation gradient at each integration point.
            J: Determinant of the deformation gradient.
            Jneg: Isochoric scaling factor J raised to the power −2/3.
            invF: Inverse deformation gradient.
            I1: First modified invariant of the deformation tensor.

        Returns:
            Stress in the solid kernel convention and its analytic derivative with respect to F.
        """

    def strain_energy_density_C3(self, F: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the strain-energy density at the integration points.

        Args:
            F: Deformation gradient at each integration point.

        Returns:
            Strain energy per unit reference volume at the integration points.
        """
