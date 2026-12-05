"""Python material parameters and dispatch to the LibTorch constitutive kernels."""

import torch

from .base import Materials_Base


class NeoHookean(Materials_Base):
    _log_volume = False

    def __init__(self, mu: torch.Tensor | float, kappa: torch.Tensor | float) -> None:
        super().__init__()
        self.type = 1
        self.mu = mu
        self.kappa = kappa

    @property
    def mu(self) -> torch.Tensor:
        return self._mu

    @mu.setter
    def mu(self, value: torch.Tensor | float) -> None:
        if type(value) == float:
            value = torch.tensor([value], dtype=torch.float32, device="cpu")
        self._mu = value.cpu() if torch.is_tensor(value) else value

    @property
    def kappa(self) -> torch.Tensor:
        return self._kappa

    @kappa.setter
    def kappa(self, value: torch.Tensor | float) -> None:
        if type(value) == float:
            value = torch.tensor([value], dtype=torch.float32, device="cpu")
        self._kappa = value.cpu() if torch.is_tensor(value) else value

    def strain_energy_density_C3(self, F: torch.Tensor = None):
        return torch.ops.torchfea.neo_energy(F, self.mu, self.kappa, self._log_volume)

    def material_Constitutive_C3(self, F, J=None, Jneg=None, invF=None, I1=None):
        return torch.ops.torchfea.neo_constitutive(
            F, self.mu, self.kappa, self._log_volume, J, Jneg, invF, I1
        )


class NeoHookeanLnJ(NeoHookean):
    _log_volume = True


class _InvariantHyperelastic(Materials_Base):
    type = 1

    @staticmethod
    def _as_parameter(value: torch.Tensor | float) -> torch.Tensor:
        if torch.is_tensor(value):
            return value.cpu()
        return torch.tensor([value], dtype=torch.get_default_dtype(), device="cpu")

    def _parameters(self):
        return [getattr(self, name) for name in self._parameter_names]

    def strain_energy_density_C3(self, F=None, I1=None, J=None):
        return torch.ops.torchfea.isotropic_energy(F, self._parameters(), self._law, J)

    def material_Constitutive_C3(self, F, J=None, Jneg=None, invF=None, I1=None):
        return torch.ops.torchfea.isotropic_constitutive(
            F, self._parameters(), self._law, J, invF
        )


class MooneyRivlin(_InvariantHyperelastic):
    """Compressible two-parameter Mooney--Rivlin material.

    Parameters follow the standard form

    ``W = c10*(I1bar - 3) + c01*(I2bar - 3) + kappa/2*(J - 1)**2``.
    ``c10`` and ``c01`` have stress units, while ``kappa`` is the bulk
    modulus used by the existing Neo-Hookean implementation."""

    _law = 0
    _parameter_names = ("c10", "c01", "kappa")

    def __init__(
        self,
        c10: torch.Tensor | float,
        c01: torch.Tensor | float,
        kappa: torch.Tensor | float,
    ) -> None:
        super().__init__()
        self.c10 = self._as_parameter(c10)
        self.c01 = self._as_parameter(c01)
        self.kappa = self._as_parameter(kappa)


class Yeoh(_InvariantHyperelastic):
    """Compressible Yeoh third-order model.

    ``W = c1*x + c2*x**2 + c3*x**3 + kappa/2*(J - 1)**2`` with
    ``x = I1bar - 3``."""

    _law = 1
    _parameter_names = ("c1", "c2", "c3", "kappa")

    def __init__(
        self,
        c1: torch.Tensor | float,
        c2: torch.Tensor | float,
        c3: torch.Tensor | float,
        kappa: torch.Tensor | float,
    ) -> None:
        super().__init__()
        self.c1 = self._as_parameter(c1)
        self.c2 = self._as_parameter(c2)
        self.c3 = self._as_parameter(c3)
        self.kappa = self._as_parameter(kappa)


class Gent(_InvariantHyperelastic):
    """Compressible Gent model with a limiting-chain extensibility ``Jm``."""

    _law = 2
    _parameter_names = ("mu", "Jm", "kappa")

    def __init__(
        self,
        mu: torch.Tensor | float,
        Jm: torch.Tensor | float,
        kappa: torch.Tensor | float,
    ) -> None:
        super().__init__()
        self.mu = self._as_parameter(mu)
        self.Jm = self._as_parameter(Jm)
        self.kappa = self._as_parameter(kappa)


class ArrudaBoyce(_InvariantHyperelastic):
    """Compressible five-term Arruda--Boyce eight-chain approximation.

    ``N`` is the number of statistical segments per chain.  The polynomial
    approximation is valid below the locking stretch; users should choose
    ``N`` sufficiently large for the expected deformation range."""

    _law = 3
    _parameter_names = ("mu", "N", "kappa")

    def __init__(
        self,
        mu: torch.Tensor | float,
        N: torch.Tensor | float,
        kappa: torch.Tensor | float,
    ) -> None:
        super().__init__()
        self.mu = self._as_parameter(mu)
        self.N = self._as_parameter(N)
        self.kappa = self._as_parameter(kappa)


class Ogden(_InvariantHyperelastic):
    """Compressible Ogden material in principal isochoric stretches.

    The energy uses the common ``(mu_p, alpha_p)`` expansion

    ``W = sum_p 2*mu_p/alpha_p**2 *
    (sum_i lambda_bar_i**alpha_p - 3) + kappa/2*(J - 1)**2``.

    ``mu`` and ``alpha`` may be scalars or one-dimensional tensors containing
    the terms of the expansion.  The tangent uses spectral divided
    differences and their repeated-eigenvalue limit, so it remains finite at
    the reference configuration."""

    _law = 4
    _parameter_names = ("mu", "alpha", "kappa")

    def __init__(
        self,
        mu: torch.Tensor | float,
        alpha: torch.Tensor | float,
        kappa: torch.Tensor | float,
    ) -> None:
        super().__init__()
        self.mu = self._as_parameter(mu).reshape(-1)
        self.alpha = self._as_parameter(alpha).reshape(-1)
        self.kappa = self._as_parameter(kappa)
        if self.mu.numel() != self.alpha.numel():
            raise ValueError("Ogden mu and alpha must have the same number of terms")
        if torch.any(self.alpha == 0):
            raise ValueError("Ogden alpha terms must be non-zero")
