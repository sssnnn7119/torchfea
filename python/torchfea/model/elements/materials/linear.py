"""Finite-strain Saint Venant--Kirchhoff material."""

from __future__ import annotations

import torch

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

    def __init__(self, E: torch.Tensor | float, nu: torch.Tensor | float) -> None:
        """
        Initialize a linear elastic material for large deformation.

        Args:
            E: Young's modulus.
            nu: Poisson's ratio.
        """
        super().__init__()
        self.type: int = 2
        self.E: torch.Tensor = (
            E.cpu()
            if torch.is_tensor(E)
            else torch.tensor([E], dtype=torch.get_default_dtype(), device="cpu")
        )
        self.nu: torch.Tensor = (
            nu.cpu()
            if torch.is_tensor(nu)
            else torch.tensor([nu], dtype=torch.get_default_dtype(), device="cpu")
        )
        self.lambda_: torch.Tensor = (
            self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        )
        self.mu: torch.Tensor = self.E / (2 * (1 + self.nu))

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
        return torch.ops.torchfea.linear_elastic_energy(F, self.lambda_, self.mu)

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
        return torch.ops.torchfea.linear_elastic_constitutive(F, self.lambda_, self.mu)
