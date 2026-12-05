#pragma once
#include "model/assembly.h"

namespace torchfea
{
    /// Attaches the equilibrium adjoint to converged GC for reverse-mode differentiation.
    /// @param[in] p_assembly Owned snapshot for delayed backward calls.
    /// @param[in] p_gc Converged reduced coordinates.
    /// @param[in] p_nodes Reference geometry with the caller's graph.
    /// @param[in] p_loads Load values with the caller's graph.
    /// @return Converged coordinates connected to the model inputs.
    at::Tensor equilibrium(std::shared_ptr<const Assembly> p_assembly, const at::Tensor &p_gc,
                           const at::Tensor &p_nodes, const at::Tensor &p_loads);

    /// Computes the total derivative of a scalar objective at equilibrium.
    /// @param[in] p_assembly Model snapshot at the solved design and work conditions.
    /// @param[in] p_design_assembly Assembly after applying the design mapping.
    /// @param[in] p_gc Independent coordinate leaf used to evaluate the objective and residual.
    /// @param[in] p_design Independent design leaf used by the caller's design mapping.
    /// @param[in] p_objective Scalar objective connected to the coordinates.
    /// @param[in] p_nodes Reference geometry after applying the design mapping.
    /// @param[in] p_loads Load values after applying the design mapping.
    /// @return Total derivative with the design tensor's shape, dtype and device.
    at::Tensor get_sensitivity(const Assembly &p_assembly, const Assembly &p_design_assembly,
                               const at::Tensor &p_gc, const at::Tensor &p_design, const at::Tensor &p_objective,
                               const at::Tensor &p_nodes, const at::Tensor &p_loads);
}
