#pragma once
#include "solver/dynamic/explicit.h"
namespace torchfea
{
    /// Advances the Newmark equations with an implicit Newton solve for each displacement.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_gc Independent generalized coordinates.
    /// @param[in] p_velocity Current generalized velocity vector.
    /// @param[in] p_mass_indices Sparse row and column indices of the mass matrix.
    /// @param[in] p_mass_values Mass entries corresponding to the sparse indices.
    /// @param[in] p_step Integration step size.
    /// @param[in] p_end End time of integration.
    /// @param[in] p_beta Newmark displacement integration coefficient.
    /// @param[in] p_gamma Newmark velocity integration coefficient.
    /// @param[in] p_iterations Number or limit of nonlinear iterations for this solve.
    /// @param[in] p_tolerance Residual tolerance for the equilibrium solve.
    /// @param[in] p_assembly_gc Generalized coordinates of the assembly.
    /// @return Sample times and corresponding coordinate, velocity and acceleration histories.
    DynamicHistory implicit_dynamics(const Assembly &p_model, const Tensor &p_gc, const Tensor &p_velocity,
                                     const Tensor &p_mass_indices, const Tensor &p_mass_values, double p_step,
                                     double p_end, double p_beta, double p_gamma, int64_t p_iterations,
                                     double p_tolerance, const std::optional<Tensor> &p_assembly_gc);
} // namespace torchfea
