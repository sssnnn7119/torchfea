#pragma once
#include "model/elements/material_region.h"
#include "model/elements/materials/material_response.h"
namespace torchfea
{
    /// Evaluates the material law of a region using F in [quadrature, cell, spatial, reference] order.
    ///
    /// @param[in] p_region Region.
    /// @param[in] p_gradient Gradient.
    /// @param[in] p_first First derivative of the coupling kinematics.
    /// @param[in] p_total Total.
    /// @param[in] p_derivatives Whether to compute the first derivative.
    /// @param[in] p_tangent Whether to assemble the tangent as well as the residual.
    /// @return Material law of a region using F in [quadrature, cell, spatial, reference] order.
    MaterialResponse region_response(const MaterialRegion &p_region, const Tensor &p_gradient,
                                     int64_t p_first, int64_t p_total, bool p_derivatives, bool p_tangent);
} // namespace torchfea
