#pragma once
#include "model/elements/materials/material_response.h"

namespace torchfea
{
    /// Evaluates the Saint Venant--Kirchhoff law with the same finite-strain kinematics as LinearElastic.
    ///
    /// @param[in] p_gradient Transposed deformation gradients [cell, reference axis, spatial axis].
    /// @param[in] p_lambda First Lamé parameter per cell.
    /// @param[in] p_mu Shear modulus per cell.
    /// @param[in] p_derivatives Requests the first Piola stress.
    /// @param[in] p_tangent Requests the analytic derivative of the stress.
    /// @return Saint Venant--Kirchhoff law with the same finite-strain kinematics as LinearElastic.
    MaterialResponse linear_elastic_response(const Tensor &p_gradient, const Tensor &p_lambda,
                                             const Tensor &p_mu, bool p_derivatives, bool p_tangent);
} // namespace torchfea
