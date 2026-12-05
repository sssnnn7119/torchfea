#pragma once
#include "model/assembly.h"
namespace torchfea
{
    using DynamicHistory =
        std::tuple<std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<double>>;
    /// Advances the reference central-difference scheme and samples the three state histories.
    ///
    /// @param[in] p_model Native model handle used for this operation.
    /// @param[in] p_gc Independent generalized coordinates.
    /// @param[in] p_velocity Current generalized velocity vector.
    /// @param[in] p_inverse_mass Reciprocal lumped mass entries.
    /// @param[in] p_step Integration step size.
    /// @param[in] p_end End time of integration.
    /// @param[in] p_storage_interval Time between saved states.
    /// @param[in] p_next_storage Next storage.
    /// @return Sample times and corresponding coordinate, velocity and acceleration histories.
    DynamicHistory explicit_dynamics(const Assembly &p_model, const Tensor &p_gc, const Tensor &p_velocity,
                                     const Tensor &p_inverse_mass, double p_step, double p_end,
                                     double p_storage_interval, double p_next_storage);
    /// Forms the reciprocal of the lumped reduced mass.
    ///
    /// @param[in] p_gc Independent generalized coordinates.
    /// @param[in] p_indices Zero-based indices into the corresponding data.
    /// @param[in] p_values Values corresponding to the entries in index order.
    /// @return Inverse diagonal masses in reduced order.
    Tensor inverse_lumped_mass(const Tensor &p_gc, const Tensor &p_indices, const Tensor &p_values);
} // namespace torchfea
