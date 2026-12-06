"""Python material parameters and dispatch to the LibTorch constitutive kernels."""

from __future__ import annotations

import torch

from torchfea import _native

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

    @property
    def _mu(self) -> torch.Tensor | float | int:
        """Return the native mu value.

        Returns:
            Shear modulus retained by the material.
        """
        return _native.neo_hookean_get_mu(self._definition_fields)

    @_mu.setter
    def _mu(self, value: torch.Tensor | float) -> None:
        """Update the native mu value.

        Args:
            value: Shear modulus retained by the material.
        """
        _native.neo_hookean_set_mu(self._definition_fields, value)

    @property
    def _kappa(self) -> torch.Tensor | float | int:
        """Return the native kappa value.

        Returns:
            Bulk modulus retained by the material.
        """
        return _native.neo_hookean_get_kappa(self._definition_fields)

    @_kappa.setter
    def _kappa(self, value: torch.Tensor | float) -> None:
        """Update the native kappa value.

        Args:
            value: Bulk modulus retained by the material.
        """
        _native.neo_hookean_set_kappa(self._definition_fields, value)

    _log_volume: bool = False

    def __init__(self, mu: torch.Tensor | float, kappa: torch.Tensor | float) -> None:
        """
        Initialize Neo Hookean with the supplied configuration.

        Args:
            mu: Shear modulus or Ogden coefficients for the selected material law.
            kappa: Bulk modulus controlling the volumetric response.
        """
        _native.neo_hookean_init(self._definition_fields, mu, kappa)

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
        _native.neo_hookean_set_shear_modulus(self._definition_fields, value)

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
        _native.neo_hookean_set_bulk_modulus(self._definition_fields, value)

    def strain_energy_density_C3(self, F: torch.Tensor | None = None) -> torch.Tensor:
        """
        Evaluate the strain-energy density at the integration points.

        Args:
            F: Deformation gradient at each integration point.

        Returns:
            Energy per unit reference volume at each integration point.
        """
        return _native.neo_energy(F, self.mu, self.kappa, self._log_volume)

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
        return _native.neo_constitutive(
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

    def _parameters(self) -> list[torch.Tensor]:
        """
        Collect the parameters used by the native integration kernel.

        Returns:
            Parameter values in the order expected by the native kernel.
        """
        return _native.materials_base_get_parameters(self._definition_fields)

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
        return _native.isotropic_energy(F, self._parameters(), self._law, J)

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
        return _native.isotropic_constitutive(F, self._parameters(), self._law, J, invF)


class MooneyRivlin(_InvariantHyperelastic):
    """
    Compressible two-parameter Mooney--Rivlin material.

    Parameters follow the standard form

    ``W = c10*(I1bar - 3) + c01*(I2bar - 3) + kappa/2*(J - 1)**2``.
    ``c10`` and ``c01`` have stress units, while ``kappa`` is the bulk
    modulus used by the existing Neo-Hookean implementation.

    Attributes:
        _law: Integer identifier of the constitutive kernel used for integration.
        c10: Coefficient of the first invariant in the Mooney–Rivlin energy.
        c01: Coefficient of the second invariant in the Mooney–Rivlin energy.
        kappa: Bulk modulus controlling the volumetric response.
    """

    @property
    def c10(self) -> torch.Tensor:
        """Return the native c10 value.

        Returns:
            Coefficient of the first invariant in the Mooney–Rivlin energy.
        """
        return _native.mooney_rivlin_get_c10(self._definition_fields)

    @c10.setter
    def c10(self, value: torch.Tensor) -> None:
        """Update the native c10 value.

        Args:
            value: Coefficient of the first invariant in the Mooney–Rivlin energy.
        """
        _native.mooney_rivlin_set_c10(self._definition_fields, value)

    @property
    def c01(self) -> torch.Tensor:
        """Return the native c01 value.

        Returns:
            Coefficient of the second invariant in the Mooney–Rivlin energy.
        """
        return _native.mooney_rivlin_get_c01(self._definition_fields)

    @c01.setter
    def c01(self, value: torch.Tensor) -> None:
        """Update the native c01 value.

        Args:
            value: Coefficient of the second invariant in the Mooney–Rivlin energy.
        """
        _native.mooney_rivlin_set_c01(self._definition_fields, value)

    @property
    def kappa(self) -> torch.Tensor:
        """Return the native kappa value.

        Returns:
            Bulk modulus controlling the volumetric response.
        """
        return _native.mooney_rivlin_get_kappa(self._definition_fields)

    @kappa.setter
    def kappa(self, value: torch.Tensor) -> None:
        """Update the native kappa value.

        Args:
            value: Bulk modulus controlling the volumetric response.
        """
        _native.mooney_rivlin_set_kappa(self._definition_fields, value)

    _law: int = 0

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
        _native.mooney_rivlin_init(self._definition_fields, c10, c01, kappa)


class Yeoh(_InvariantHyperelastic):
    """
    Compressible Yeoh third-order model.

    ``W = c1*x + c2*x**2 + c3*x**3 + kappa/2*(J - 1)**2`` with
    ``x = I1bar - 3``.

    Attributes:
        _law: Integer identifier of the constitutive kernel used for integration.
        c1: Coefficient of the linear invariant term in the Yeoh energy.
        c2: Coefficient of the quadratic invariant term in the Yeoh energy.
        c3: Coefficient of the cubic invariant term in the Yeoh energy.
        kappa: Bulk modulus controlling the volumetric response.
    """

    @property
    def c1(self) -> torch.Tensor:
        """Return the native c1 value.

        Returns:
            Coefficient of the linear invariant term in the Yeoh energy.
        """
        return _native.yeoh_get_c1(self._definition_fields)

    @c1.setter
    def c1(self, value: torch.Tensor) -> None:
        """Update the native c1 value.

        Args:
            value: Coefficient of the linear invariant term in the Yeoh energy.
        """
        _native.yeoh_set_c1(self._definition_fields, value)

    @property
    def c2(self) -> torch.Tensor:
        """Return the native c2 value.

        Returns:
            Coefficient of the quadratic invariant term in the Yeoh energy.
        """
        return _native.yeoh_get_c2(self._definition_fields)

    @c2.setter
    def c2(self, value: torch.Tensor) -> None:
        """Update the native c2 value.

        Args:
            value: Coefficient of the quadratic invariant term in the Yeoh energy.
        """
        _native.yeoh_set_c2(self._definition_fields, value)

    @property
    def c3(self) -> torch.Tensor:
        """Return the native c3 value.

        Returns:
            Coefficient of the cubic invariant term in the Yeoh energy.
        """
        return _native.yeoh_get_c3(self._definition_fields)

    @c3.setter
    def c3(self, value: torch.Tensor) -> None:
        """Update the native c3 value.

        Args:
            value: Coefficient of the cubic invariant term in the Yeoh energy.
        """
        _native.yeoh_set_c3(self._definition_fields, value)

    @property
    def kappa(self) -> torch.Tensor:
        """Return the native kappa value.

        Returns:
            Bulk modulus controlling the volumetric response.
        """
        return _native.yeoh_get_kappa(self._definition_fields)

    @kappa.setter
    def kappa(self, value: torch.Tensor) -> None:
        """Update the native kappa value.

        Args:
            value: Bulk modulus controlling the volumetric response.
        """
        _native.yeoh_set_kappa(self._definition_fields, value)

    _law: int = 1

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
        _native.yeoh_init(self._definition_fields, c1, c2, c3, kappa)


class Gent(_InvariantHyperelastic):
    """
    Compressible Gent model with a limiting-chain extensibility ``Jm``.

    Attributes:
        _law: Integer identifier of the constitutive kernel used for integration.
        mu: Shear modulus or Ogden coefficients for the selected material law.
        Jm: Limiting extensibility parameter of the Gent law.
        kappa: Bulk modulus controlling the volumetric response.
    """

    @property
    def mu(self) -> torch.Tensor:
        """Return the native mu value.

        Returns:
            Shear modulus or Ogden coefficients for the selected material law.
        """
        return _native.gent_get_mu(self._definition_fields)

    @mu.setter
    def mu(self, value: torch.Tensor) -> None:
        """Update the native mu value.

        Args:
            value: Shear modulus or Ogden coefficients for the selected material law.
        """
        _native.gent_set_mu(self._definition_fields, value)

    @property
    def Jm(self) -> torch.Tensor:
        """Return the native Jm value.

        Returns:
            Limiting extensibility parameter of the Gent law.
        """
        return _native.gent_get_jm(self._definition_fields)

    @Jm.setter
    def Jm(self, value: torch.Tensor) -> None:
        """Update the native Jm value.

        Args:
            value: Limiting extensibility parameter of the Gent law.
        """
        _native.gent_set_jm(self._definition_fields, value)

    @property
    def kappa(self) -> torch.Tensor:
        """Return the native kappa value.

        Returns:
            Bulk modulus controlling the volumetric response.
        """
        return _native.gent_get_kappa(self._definition_fields)

    @kappa.setter
    def kappa(self, value: torch.Tensor) -> None:
        """Update the native kappa value.

        Args:
            value: Bulk modulus controlling the volumetric response.
        """
        _native.gent_set_kappa(self._definition_fields, value)

    _law: int = 2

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
        _native.gent_init(self._definition_fields, mu, Jm, kappa)


class ArrudaBoyce(_InvariantHyperelastic):
    """
    Compressible five-term Arruda--Boyce eight-chain approximation.

    ``N`` is the number of statistical segments per chain.  The polynomial
    approximation is valid below the locking stretch; users should choose
    ``N`` sufficiently large for the expected deformation range.

    Attributes:
        _law: Integer identifier of the constitutive kernel used for integration.
        mu: Shear modulus or Ogden coefficients for the selected material law.
        N: Chain extensibility parameter of the Arruda–Boyce law.
        kappa: Bulk modulus controlling the volumetric response.
    """

    @property
    def mu(self) -> torch.Tensor:
        """Return the native mu value.

        Returns:
            Shear modulus or Ogden coefficients for the selected material law.
        """
        return _native.arruda_boyce_get_mu(self._definition_fields)

    @mu.setter
    def mu(self, value: torch.Tensor) -> None:
        """Update the native mu value.

        Args:
            value: Shear modulus or Ogden coefficients for the selected material law.
        """
        _native.arruda_boyce_set_mu(self._definition_fields, value)

    @property
    def N(self) -> torch.Tensor:
        """Return the native N value.

        Returns:
            Chain extensibility parameter of the Arruda–Boyce law.
        """
        return _native.arruda_boyce_get_n(self._definition_fields)

    @N.setter
    def N(self, value: torch.Tensor) -> None:
        """Update the native N value.

        Args:
            value: Chain extensibility parameter of the Arruda–Boyce law.
        """
        _native.arruda_boyce_set_n(self._definition_fields, value)

    @property
    def kappa(self) -> torch.Tensor:
        """Return the native kappa value.

        Returns:
            Bulk modulus controlling the volumetric response.
        """
        return _native.arruda_boyce_get_kappa(self._definition_fields)

    @kappa.setter
    def kappa(self, value: torch.Tensor) -> None:
        """Update the native kappa value.

        Args:
            value: Bulk modulus controlling the volumetric response.
        """
        _native.arruda_boyce_set_kappa(self._definition_fields, value)

    _law: int = 3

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
        _native.arruda_boyce_init(self._definition_fields, mu, N, kappa)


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
        mu: Shear modulus or Ogden coefficients for the selected material law.
        alpha: Ogden stretch exponents.
        kappa: Bulk modulus controlling the volumetric response.
    """

    @property
    def mu(self) -> torch.Tensor:
        """Return the native mu value.

        Returns:
            Shear modulus or Ogden coefficients for the selected material law.
        """
        return _native.ogden_get_mu(self._definition_fields)

    @mu.setter
    def mu(self, value: torch.Tensor) -> None:
        """Update the native mu value.

        Args:
            value: Shear modulus or Ogden coefficients for the selected material law.
        """
        _native.ogden_set_mu(self._definition_fields, value)

    @property
    def alpha(self) -> torch.Tensor:
        """Return the native alpha value.

        Returns:
            Ogden stretch exponents.
        """
        return _native.ogden_get_alpha(self._definition_fields)

    @alpha.setter
    def alpha(self, value: torch.Tensor) -> None:
        """Update the native alpha value.

        Args:
            value: Ogden stretch exponents.
        """
        _native.ogden_set_alpha(self._definition_fields, value)

    @property
    def kappa(self) -> torch.Tensor:
        """Return the native kappa value.

        Returns:
            Bulk modulus controlling the volumetric response.
        """
        return _native.ogden_get_kappa(self._definition_fields)

    @kappa.setter
    def kappa(self, value: torch.Tensor) -> None:
        """Update the native kappa value.

        Args:
            value: Bulk modulus controlling the volumetric response.
        """
        _native.ogden_set_kappa(self._definition_fields, value)

    _law: int = 4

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
        _native.ogden_init(self._definition_fields, mu, alpha, kappa)
