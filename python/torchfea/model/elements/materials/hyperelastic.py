"""Python material parameters and dispatch to the LibTorch constitutive kernels."""

from __future__ import annotations

import torch

from .base import Materials_Base


class NeoHookean(Materials_Base):
    """
    Represent a compressible neo-Hookean solid.

    Attributes:
        _log_volume: Whether to use the logarithmic volumetric strain-energy term.
        type: Identifier of the material or record type.
        mu: Shear modulus or Ogden coefficients for the selected material law.
        kappa: Bulk modulus controlling the volumetric response.
        _mu: Shear modulus retained by the material.
        _kappa: Bulk modulus retained by the material.
    """

    _log_volume: bool = False

    def __init__(self, mu: torch.Tensor | float, kappa: torch.Tensor | float) -> None:
        """
        Initialize Neo Hookean with the supplied configuration.

        Args:
            mu: Shear modulus or Ogden coefficients for the selected material law.
            kappa: Bulk modulus controlling the volumetric response.
        """
        super().__init__()
        self.type: int = 1
        self.mu = mu
        self.kappa = kappa

    @property
    def mu(self) -> torch.Tensor | float:
        """
        Return shear modulus used by the constitutive law.

        Returns:
            Shear modulus used by the constitutive law.
        """
        return self._mu

    @mu.setter
    def mu(self, value: torch.Tensor | float) -> None:
        """
        Set shear modulus used by the constitutive law.

        Args:
            value: Shear modulus used by the constitutive law.
        """
        if type(value) == float:
            value = torch.tensor([value], dtype=torch.float32, device="cpu")
        self._mu: torch.Tensor | float | int = (
            value.cpu() if torch.is_tensor(value) else value
        )

    @property
    def kappa(self) -> torch.Tensor | float:
        """
        Return bulk modulus used by the constitutive law.

        Returns:
            Bulk modulus used by the constitutive law.
        """
        return self._kappa

    @kappa.setter
    def kappa(self, value: torch.Tensor | float) -> None:
        """
        Set bulk modulus used by the constitutive law.

        Args:
            value: Bulk modulus used by the constitutive law.
        """
        if type(value) == float:
            value = torch.tensor([value], dtype=torch.float32, device="cpu")
        self._kappa: torch.Tensor | float | int = (
            value.cpu() if torch.is_tensor(value) else value
        )

    def strain_energy_density_C3(self, F: torch.Tensor | None = None) -> torch.Tensor:
        """
        Evaluate the strain-energy density at the integration points.

        Args:
            F: Deformation gradient at each integration point.

        Returns:
            Energy per unit reference volume at each integration point.
        """
        return torch.ops.torchfea.neo_energy(F, self.mu, self.kappa, self._log_volume)

    def material_Constitutive_C3(
        self,
        F: torch.Tensor,
        J: torch.Tensor | None = None,
        Jneg: torch.Tensor | None = None,
        invF: torch.Tensor | None = None,
        I1: torch.Tensor | None = None,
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
            Stress in the element kernel's convention and its derivative with
            respect to F.
        """
        return torch.ops.torchfea.neo_constitutive(
            F, self.mu, self.kappa, self._log_volume, J, Jneg, invF, I1
        )


class NeoHookeanLnJ(NeoHookean):
    """
    Use the logarithmic volumetric term of the neo-Hookean energy.

    Attributes:
        _log_volume: Whether to use the logarithmic volumetric strain-energy term.
    """

    _log_volume: bool = True


class _InvariantHyperelastic(Materials_Base):
    """
    Base for compressible isotropic models using modified invariants.

    Attributes:
        type: Identifier of the material or record type.
    """

    type: int = 1

    @staticmethod
    def _as_parameter(value: torch.Tensor | float) -> torch.Tensor:
        """
        Convert a material parameter to a host tensor.

        Args:
            value: Value to store or convert.

        Returns:
            Material parameter tensor on the CPU.
        """
        if torch.is_tensor(value):
            return value.cpu()
        return torch.tensor([value], dtype=torch.get_default_dtype(), device="cpu")

    def _parameters(self) -> list[torch.Tensor]:
        """
        Collect the parameters used by the native integration kernel.

        Returns:
            Parameter values in the order expected by the native kernel.
        """
        return [getattr(self, name) for name in self._parameter_names]

    def strain_energy_density_C3(
        self,
        F: torch.Tensor | None = None,
        I1: torch.Tensor | None = None,
        J: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Evaluate the strain-energy density at the integration points.

        Args:
            F: Deformation gradient at each integration point.
            I1: First modified invariant of the deformation tensor.
            J: Determinant of the deformation gradient.

        Returns:
            Energy per unit reference volume at each integration point.
        """
        return torch.ops.torchfea.isotropic_energy(F, self._parameters(), self._law, J)

    def material_Constitutive_C3(
        self,
        F: torch.Tensor,
        J: torch.Tensor | None = None,
        Jneg: torch.Tensor | None = None,
        invF: torch.Tensor | None = None,
        I1: torch.Tensor | None = None,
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
            Stress in the element kernel's convention and its derivative with
            respect to F.
        """
        return torch.ops.torchfea.isotropic_constitutive(
            F, self._parameters(), self._law, J, invF
        )


class MooneyRivlin(_InvariantHyperelastic):
    """
    Compressible two-parameter Mooney--Rivlin material.

    Parameters follow the standard form

    ``W = c10*(I1bar - 3) + c01*(I2bar - 3) + kappa/2*(J - 1)**2``.
    ``c10`` and ``c01`` have stress units, while ``kappa`` is the bulk
    modulus used by the existing Neo-Hookean implementation.

    Attributes:
        _law: Integer identifier of the constitutive kernel used for integration.
        _parameter_names: Attribute names in the parameter order of the constitutive
            law.
        c10: Coefficient of the first invariant in the Mooney–Rivlin energy.
        c01: Coefficient of the second invariant in the Mooney–Rivlin energy.
        kappa: Bulk modulus controlling the volumetric response.
    """

    _law: int = 0
    _parameter_names: tuple[str, ...] = ("c10", "c01", "kappa")

    def __init__(
        self,
        c10: torch.Tensor | float,
        c01: torch.Tensor | float,
        kappa: torch.Tensor | float,
    ) -> None:
        """
        Initialize Mooney Rivlin with the supplied configuration.

        Args:
            c10: Coefficient of the first invariant in the Mooney–Rivlin energy.
            c01: Coefficient of the second invariant in the Mooney–Rivlin energy.
            kappa: Bulk modulus controlling the volumetric response.
        """
        super().__init__()
        self.c10: torch.Tensor = self._as_parameter(c10)
        self.c01: torch.Tensor = self._as_parameter(c01)
        self.kappa: torch.Tensor = self._as_parameter(kappa)


class Yeoh(_InvariantHyperelastic):
    """
    Compressible Yeoh third-order model.

    ``W = c1*x + c2*x**2 + c3*x**3 + kappa/2*(J - 1)**2`` with
    ``x = I1bar - 3``.

    Attributes:
        _law: Integer identifier of the constitutive kernel used for integration.
        _parameter_names: Attribute names in the parameter order of the constitutive
            law.
        c1: Coefficient of the linear invariant term in the Yeoh energy.
        c2: Coefficient of the quadratic invariant term in the Yeoh energy.
        c3: Coefficient of the cubic invariant term in the Yeoh energy.
        kappa: Bulk modulus controlling the volumetric response.
    """

    _law: int = 1
    _parameter_names: tuple[str, ...] = ("c1", "c2", "c3", "kappa")

    def __init__(
        self,
        c1: torch.Tensor | float,
        c2: torch.Tensor | float,
        c3: torch.Tensor | float,
        kappa: torch.Tensor | float,
    ) -> None:
        """
        Initialize Yeoh with the supplied configuration.

        Args:
            c1: Coefficient of the linear invariant term in the Yeoh energy.
            c2: Coefficient of the quadratic invariant term in the Yeoh energy.
            c3: Coefficient of the cubic invariant term in the Yeoh energy.
            kappa: Bulk modulus controlling the volumetric response.
        """
        super().__init__()
        self.c1: torch.Tensor = self._as_parameter(c1)
        self.c2: torch.Tensor = self._as_parameter(c2)
        self.c3: torch.Tensor = self._as_parameter(c3)
        self.kappa: torch.Tensor = self._as_parameter(kappa)


class Gent(_InvariantHyperelastic):
    """
    Compressible Gent model with a limiting-chain extensibility ``Jm``.

    Attributes:
        _law: Integer identifier of the constitutive kernel used for integration.
        _parameter_names: Attribute names in the parameter order of the constitutive
            law.
        mu: Shear modulus or Ogden coefficients for the selected material law.
        Jm: Limiting extensibility parameter of the Gent law.
        kappa: Bulk modulus controlling the volumetric response.
    """

    _law: int = 2
    _parameter_names: tuple[str, ...] = ("mu", "Jm", "kappa")

    def __init__(
        self,
        mu: torch.Tensor | float,
        Jm: torch.Tensor | float,
        kappa: torch.Tensor | float,
    ) -> None:
        """
        Initialize Gent with the supplied configuration.

        Args:
            mu: Shear modulus or Ogden coefficients for the selected material law.
            Jm: Limiting extensibility parameter of the Gent law.
            kappa: Bulk modulus controlling the volumetric response.
        """
        super().__init__()
        self.mu: torch.Tensor = self._as_parameter(mu)
        self.Jm: torch.Tensor = self._as_parameter(Jm)
        self.kappa: torch.Tensor = self._as_parameter(kappa)


class ArrudaBoyce(_InvariantHyperelastic):
    """
    Compressible five-term Arruda--Boyce eight-chain approximation.

    ``N`` is the number of statistical segments per chain.  The polynomial
    approximation is valid below the locking stretch; users should choose
    ``N`` sufficiently large for the expected deformation range.

    Attributes:
        _law: Integer identifier of the constitutive kernel used for integration.
        _parameter_names: Attribute names in the parameter order of the constitutive
            law.
        mu: Shear modulus or Ogden coefficients for the selected material law.
        N: Chain extensibility parameter of the Arruda–Boyce law.
        kappa: Bulk modulus controlling the volumetric response.
    """

    _law: int = 3
    _parameter_names: tuple[str, ...] = ("mu", "N", "kappa")

    def __init__(
        self,
        mu: torch.Tensor | float,
        N: torch.Tensor | float,
        kappa: torch.Tensor | float,
    ) -> None:
        """
        Initialize Arruda Boyce with the supplied configuration.

        Args:
            mu: Shear modulus or Ogden coefficients for the selected material law.
            N: Chain extensibility parameter of the Arruda–Boyce law.
            kappa: Bulk modulus controlling the volumetric response.
        """
        super().__init__()
        self.mu: torch.Tensor = self._as_parameter(mu)
        self.N: torch.Tensor = self._as_parameter(N)
        self.kappa: torch.Tensor = self._as_parameter(kappa)


class Ogden(_InvariantHyperelastic):
    """
    Compressible Ogden material in principal isochoric stretches.

    The energy uses the common ``(mu_p, alpha_p)`` expansion

    ``W = sum_p 2*mu_p/alpha_p**2 *
    (sum_i lambda_bar_i**alpha_p - 3) + kappa/2*(J - 1)**2``.

    ``mu`` and ``alpha`` may be scalars or one-dimensional tensors containing
    the terms of the expansion.  The tangent uses spectral divided
    differences and their repeated-eigenvalue limit, so it remains finite at
    the reference configuration.

    Attributes:
        _law: Integer identifier of the constitutive kernel used for integration.
        _parameter_names: Attribute names in the parameter order of the constitutive
            law.
        mu: Shear modulus or Ogden coefficients for the selected material law.
        alpha: Ogden stretch exponents.
        kappa: Bulk modulus controlling the volumetric response.
    """

    _law: int = 4
    _parameter_names: tuple[str, ...] = ("mu", "alpha", "kappa")

    def __init__(
        self,
        mu: torch.Tensor | float,
        alpha: torch.Tensor | float,
        kappa: torch.Tensor | float,
    ) -> None:
        """
        Initialize Ogden with the supplied configuration.

        Args:
            mu: Shear modulus or Ogden coefficients for the selected material law.
            alpha: Ogden stretch exponents.
            kappa: Bulk modulus controlling the volumetric response.
        """
        super().__init__()
        self.mu: torch.Tensor = self._as_parameter(mu).reshape(-1)
        self.alpha: torch.Tensor = self._as_parameter(alpha).reshape(-1)
        self.kappa: torch.Tensor = self._as_parameter(kappa)
        if self.mu.numel() != self.alpha.numel():
            raise ValueError("Ogden mu and alpha must have the same number of terms")
        if torch.any(self.alpha == 0):
            raise ValueError("Ogden alpha terms must be non-zero")
