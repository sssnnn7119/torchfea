#pragma once
#include "model/assembly.h"
namespace torchfea
{
    using DynamicHistory =
        std::tuple<std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<double>>;
    /// Advances the reference central-difference scheme and samples the three state histories.
    DynamicHistory explicit_dynamics(const Assembly &p_model, const Tensor &p_gc, const Tensor &p_velocity,
                                     const Tensor &p_inverse_mass, double p_step, double p_end,
                                     double p_storage_interval, double p_next_storage);
    Tensor inverse_lumped_mass(const Tensor &p_gc, const Tensor &p_indices, const Tensor &p_values);
} // namespace torchfea
