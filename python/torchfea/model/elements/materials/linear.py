"""Finite-strain Saint Venant--Kirchhoff material."""

from __future__ import annotations

import torch

from torchfea import _native

from .base import Materials_Base


class LinearElastic(Materials_Base):
    """
    Saint Venant--Kirchhoff material written in the existing material API.

    Attributes:
        type: Identifier of the material or record type.
        E: Young's modulus.
        nu: Poisson's ratio.
        lambda_: First Lamé parameter of the elastic material.
        mu: Shear modulus or Ogden coefficients for the selected material law.
    """

    @property
    def E(self) -> torch.Tensor:
        """Return the native E value.

        Returns:
            Young's modulus.
        """
        return _native.linear_elastic_get_e(self._definition_fields)

    @E.setter
    def E(self, value: torch.Tensor) -> None:
        """Update the native E value.

        Args:
            value: Young's modulus.
        """
        _native.linear_elastic_set_e(self._definition_fields, value)

    @property
    def nu(self) -> torch.Tensor:
        """Return the native nu value.

        Returns:
            Poisson's ratio.
        """
        return _native.linear_elastic_get_nu(self._definition_fields)

    @nu.setter
    def nu(self, value: torch.Tensor) -> None:
        """Update the native nu value.

        Args:
            value: Poisson's ratio.
        """
        _native.linear_elastic_set_nu(self._definition_fields, value)

    @property
    def lambda_(self) -> torch.Tensor:
        """Return the native lambda value.

        Returns:
            First Lamé parameter of the elastic material.
        """
        return _native.linear_elastic_get_lambda(self._definition_fields)

    @lambda_.setter
    def lambda_(self, value: torch.Tensor) -> None:
        """Update the native lambda value.

        Args:
            value: First Lamé parameter of the elastic material.
        """
        _native.linear_elastic_set_lambda(self._definition_fields, value)

    @property
    def mu(self) -> torch.Tensor:
        """Return the native mu value.

        Returns:
            Shear modulus or Ogden coefficients for the selected material law.
        """
        return _native.linear_elastic_get_mu(self._definition_fields)

    @mu.setter
    def mu(self, value: torch.Tensor) -> None:
        """Update the native mu value.

        Args:
            value: Shear modulus or Ogden coefficients for the selected material law.
        """
        _native.linear_elastic_set_mu(self._definition_fields, value)

    def __init__(self, E: torch.Tensor | float, nu: torch.Tensor | float) -> None:
        """
        Initialize a linear elastic material for large deformation.

        Args:
            E: Young's modulus.
            nu: Poisson's ratio.
        """
        _native.linear_elastic_init(self._definition_fields, E, nu)

    def strain_energy_density_C3(
        self,
        F: torch.Tensor | None = None,
        I1: torch.Tensor | None = None,
        J: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Returns the energy density at each integration point and element.

        Args:
            F: Deformation gradient at each integration point.
            I1: First modified invariant of the deformation tensor.
            J: Determinant of the deformation gradient.

        Returns:
            Energy per unit reference volume at each integration point.
        """
        return _native.linear_elastic_energy(F, self.lambda_, self.mu)

    def material_Constitutive_C3(
        self,
        F: torch.Tensor,
        J: torch.Tensor | None = None,
        Jneg: torch.Tensor | None = None,
        invF: torch.Tensor | None = None,
        I1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns P.T and its analytic derivative with respect to F.

        Args:
            F: Deformation gradient at each integration point.
            J: Determinant of the deformation gradient.
            Jneg: Isochoric scaling factor J raised to the power −2/3.
            invF: Inverse deformation gradient.
            I1: First modified invariant of the deformation tensor.

        Returns:
            Stress in the element kernel's convention and its derivative with
            respect to F.
        """
        return _native.linear_elastic_constitutive(F, self.lambda_, self.mu)
