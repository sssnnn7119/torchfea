#pragma once
#include "utils/tensor.h"
namespace torchfea
{
    /// Iterates on a CSR matrix until the squared residual reaches tol times the initial RHS norm squared.
    ///
    /// @param[in] p_matrix Coefficient matrix of the linear system.
    /// @param[in] p_rhs Right-hand side of the linear system.
    /// @param[in] p_initial Starting coordinates in reduced degree-of-freedom order.
    /// @param[in] p_tolerance Residual tolerance for the equilibrium solve.
    /// @param[in] p_max_iterations Max iterations.
    /// @return Conjugate gradient.
    Tensor conjugate_gradient(const Tensor &p_matrix, const Tensor &p_rhs, const Tensor &p_initial,
                              double p_tolerance, int64_t p_max_iterations);
} // namespace torchfea
