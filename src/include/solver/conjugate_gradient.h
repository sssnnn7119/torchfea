#pragma once
#include "utils/tensor.h"
namespace torchfea
{
    /// Iterates on a CSR matrix until the squared residual reaches tol times the initial RHS norm squared.
    Tensor conjugate_gradient(const Tensor &p_matrix, const Tensor &p_rhs, const Tensor &p_initial,
                              double p_tolerance, int64_t p_max_iterations);
} // namespace torchfea
