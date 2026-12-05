"""Finite-strain Saint Venant--Kirchhoff material."""

import torch

from .base import Materials_Base


class LinearElastic(Materials_Base):
    def __init__(self, E: torch.Tensor | float, nu: torch.Tensor | float) -> None:
        super().__init__()
        self.type = 2
        self.E = (
            E.cpu()
            if torch.is_tensor(E)
            else torch.tensor([E], dtype=torch.get_default_dtype(), device="cpu")
        )
        self.nu = (
            nu.cpu()
            if torch.is_tensor(nu)
            else torch.tensor([nu], dtype=torch.get_default_dtype(), device="cpu")
        )
        self.lambda_ = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        self.mu = self.E / (2 * (1 + self.nu))

    def strain_energy_density_C3(self, F=None, I1=None, J=None):
        """Returns the energy density at each integration point and element."""
        return torch.ops.torchfea.linear_elastic_energy(F, self.lambda_, self.mu)

    def material_Constitutive_C3(self, F, J=None, Jneg=None, invF=None, I1=None):
        """Returns P.T and its analytic derivative with respect to F."""
        return torch.ops.torchfea.linear_elastic_constitutive(F, self.lambda_, self.mu)
