#pragma once
#include "model/assembly.h"
#include "utils/tensor.h"

namespace torchfea
{
    /// Computes the load columns of dGC/dp at equilibrium, in the caller's load order.
    Tensor load_jacobian(const Assembly &p_assembly, const Tensor &p_gc, at::IntArrayRef p_columns);
    /// Returns the reduced residual and the COO indices and values of its analytic tangent.
    std::tuple<Tensor, Tensor, Tensor> reduced_stiffness(const Assembly &p_assembly, const Tensor &p_gc);
} // namespace torchfea
