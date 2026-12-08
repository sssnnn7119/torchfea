#pragma once

#include <torch/types.h>

namespace torchfea
{
    /// Computes the three-dimensional axial force tangent.
    ///
    /// @param[in] p_d Current end-to-end vector [3].
    /// @param[in] p_k Scalar axial stiffness.
    /// @param[in] p_L0 Scalar unstretched length.
    /// @param[in] p_eps Return zero below this separation.
    /// @return Force derivative [3, 3] in the dtype and device of p_d.
    torch::Tensor _spring_tangent_block(const torch::Tensor &p_d, const torch::Tensor &p_k,
                                        const torch::Tensor &p_L0, double p_eps = 1e-12);
} // namespace torchfea
