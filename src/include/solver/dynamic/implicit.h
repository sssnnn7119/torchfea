#pragma once
#include "solver/dynamic/explicit.h"
namespace torchfea
{
    /// Advances the Newmark equations with an implicit Newton solve for each displacement.
    DynamicHistory implicit_dynamics(const Assembly &p_model, const Tensor &p_gc, const Tensor &p_velocity,
                                     const Tensor &p_mass_indices, const Tensor &p_mass_values, double p_step,
                                     double p_end, double p_beta, double p_gamma, int64_t p_iterations,
                                     double p_tolerance, const std::optional<Tensor> &p_assembly_gc);
} // namespace torchfea
