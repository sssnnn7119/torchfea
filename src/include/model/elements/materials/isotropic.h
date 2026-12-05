#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    enum class IsotropicLaw
    {
        MooneyRivlin,
        Yeoh,
        Gent,
        ArrudaBoyce,
        Ogden
    };

    /// Computes the strain energy density over the [quadrature point, element] field.
    ///
    /// @param[in] law Selected isotropic constitutive law.
    /// @param[in] parameters Parameters in the order required by the constitutive law.
    /// @param[in] F Deformation gradient at each integration point.
    /// @param[in] determinant Determinant of the deformation gradient.
    /// @return Strain energy density over the [quadrature point, element] field.
    Tensor isotropic_energy(IsotropicLaw law, at::TensorList parameters, const Tensor &F,
                            const std::optional<Tensor> &determinant);

    /// Returns the transposed first Piola stress and its analytical derivative with respect to F.
    ///
    /// @param[in] law Selected isotropic constitutive law.
    /// @param[in] parameters Parameters in the order required by the constitutive law.
    /// @param[in] F Deformation gradient at each integration point.
    /// @param[in] determinant Determinant of the deformation gradient.
    /// @param[in] inverse Whether to apply the inverse mapping.
    /// @return Transposed first Piola stress and its analytical derivative with respect to F.
    std::tuple<Tensor, Tensor> isotropic_constitutive(IsotropicLaw law, at::TensorList parameters,
                                                      const Tensor &F,
                                                      const std::optional<Tensor> &determinant,
                                                      const std::optional<Tensor> &inverse);
} // namespace torchfea
