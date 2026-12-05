#pragma once
#include "model/elements/materials/material_response.h"

namespace torchfea
{
    /// Evaluates isochoric Neo-Hookean and quadratic volumetric terms.
    /// @param[in] p_gradient Deformation gradients [cell, reference axis, spatial axis].
    /// @param[in] p_mu Shear modulus per cell.
    /// @param[in] p_kappa Bulk modulus per cell.
    /// @param[in] p_derivatives Requests first Piola stress and material tangent.
    /// @return Energy density and the requested derivatives with respect to the gradient.
    MaterialResponse neo_hookean_response(const Tensor &p_gradient, const Tensor &p_mu, const Tensor &p_kappa,
                                          bool p_derivatives, bool p_tangent = true);
    Tensor neo_energy(const Tensor &F, const Tensor &mu, const Tensor &kappa, bool logarithmic);
    std::tuple<Tensor, Tensor> neo_constitutive(const Tensor &F, const Tensor &mu, const Tensor &kappa,
                                                bool logarithmic,
                                                const std::optional<Tensor> &determinant = {},
                                                const std::optional<Tensor> &isochoric_scale = {},
                                                const std::optional<Tensor> &inverse = {},
                                                const std::optional<Tensor> &first_invariant = {});
} // namespace torchfea
