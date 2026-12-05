#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    /// Evaluates Rodrigues rotation with a smooth limit at zero angle.
    /// @param[in] p_rotation_vector Three exponential-map rotation coordinates.
    /// @return Rotation matrix.
    Tensor rotation(const Tensor &p_rotation_vector);
    /// Returns R and its analytic first and second derivatives with the derivative axes last.
    ///
    /// @param[in] p_z Z.
    /// @return R and its analytic first and second derivatives with the derivative axes last.
    std::tuple<Tensor, Tensor, Tensor> rotation_derivatives(const Tensor &p_z);
} // namespace torchfea
