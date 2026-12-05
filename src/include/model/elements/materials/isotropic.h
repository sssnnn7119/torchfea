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
    Tensor isotropic_energy(IsotropicLaw law, at::TensorList parameters, const Tensor &F,
                            const std::optional<Tensor> &determinant);

    /// Returns the transposed first Piola stress and its analytical derivative with respect to F.
    std::tuple<Tensor, Tensor> isotropic_constitutive(IsotropicLaw law, at::TensorList parameters,
                                                      const Tensor &F,
                                                      const std::optional<Tensor> &determinant,
                                                      const std::optional<Tensor> &inverse);
} // namespace torchfea
