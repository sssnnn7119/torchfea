#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    /// Evaluates Rodrigues rotation with a smooth limit at zero angle.
    /// @param[in] p_rotation_vector Three exponential-map rotation coordinates.
    /// @return Rotation matrix.
    Tensor rotation(const Tensor &p_rotation_vector);
} // namespace torchfea
