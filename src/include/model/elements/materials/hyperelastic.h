#pragma once
#include "model/elements/materials/material_response.h"

namespace torchfea
{
    /// Evaluates isochoric Neo-Hookean and quadratic volumetric terms.
    ///
    /// @param[in] p_gradient Deformation gradients [cell, reference axis, spatial axis].
    /// @param[in] p_mu Shear modulus per cell.
    /// @param[in] p_kappa Bulk modulus per cell.
    /// @param[in] p_derivatives Requests first Piola stress and material tangent.
    /// @param[in] p_tangent Whether to assemble the tangent as well as the residual.
    /// @return Energy density and the requested derivatives with respect to the gradient.
    MaterialResponse neo_hookean_response(const Tensor &p_gradient, const Tensor &p_mu, const Tensor &p_kappa,
                                          bool p_derivatives, bool p_tangent = true);
    /// Evaluates the neo-Hookean strain-energy density.
    ///
    /// @param[in] F Deformation gradient at each integration point.
    /// @param[in] mu Shear modulus of the material.
    /// @param[in] kappa Bulk modulus of the material.
    /// @param[in] logarithmic Whether to use the logarithmic volumetric energy.
    /// @return Neo-Hookean strain-energy density.
    Tensor neo_energy(const Tensor &F, const Tensor &mu, const Tensor &kappa, bool logarithmic);
    /// Evaluates the neo-Hookean stress and material tangent.
    ///
    /// @param[in] F Deformation gradient at each integration point.
    /// @param[in] mu Shear modulus of the material.
    /// @param[in] kappa Bulk modulus of the material.
    /// @param[in] logarithmic Whether to use the logarithmic volumetric energy.
    /// @param[in] determinant Determinant of the deformation gradient.
    /// @param[in] isochoric_scale Volume correction for the isochoric response.
    /// @param[in] inverse Whether to apply the inverse mapping.
    /// @param[in] first_invariant First invariant of the deformation tensor.
    /// @return Stress and tangent tensors.
    std::tuple<Tensor, Tensor> neo_constitutive(const Tensor &F, const Tensor &mu, const Tensor &kappa,
                                                bool logarithmic,
                                                const std::optional<Tensor> &determinant = {},
                                                const std::optional<Tensor> &isochoric_scale = {},
                                                const std::optional<Tensor> &inverse = {},
                                                const std::optional<Tensor> &first_invariant = {});
} // namespace torchfea
