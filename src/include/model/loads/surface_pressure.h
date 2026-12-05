#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    /// Evaluates the public pressure energy or the analytic nodal force and tangent in local axis-major
    /// order.
    std::vector<Tensor> surface_pressure(const Tensor &p_positions, at::TensorList p_faces,
                                         const Tensor &p_pressure, int64_t p_offset, int64_t p_order);
} // namespace torchfea
