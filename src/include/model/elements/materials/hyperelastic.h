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
    MaterialResponse neo_hookean_response(const Tensor &p_gradient, const Tensor &p_mu,
                                          const Tensor &p_kappa, bool p_derivatives, bool p_tangent = true);
} // namespace torchfea
