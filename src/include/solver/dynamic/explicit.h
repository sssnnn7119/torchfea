#pragma once
#include "solver/basesolver.h"
#include "solver/dynamic/result.h"

namespace torchfea
{
    /// Advances the model with the explicit central-difference scheme.
    class DynamicExplicitSolver final : public BaseSolver
    {
      public:
        /// Configures a time step and the sampling interval.
        /// @param[in] p_step Integration step in seconds.
        /// @param[in] p_end End time in seconds.
        /// @param[in] p_storage_interval Time between saved states.
        DynamicExplicitSolver(double p_step, double p_end, double p_storage_interval);
        /// Advances the reduced coordinates and samples the dynamic state.
        /// @param[in] p_assembly Model used to evaluate the nodal forces.
        /// @param[in] p_gc Initial generalized coordinates.
        /// @param[in] p_velocity Initial generalized velocity.
        /// @param[in] p_inverse_mass Reciprocal lumped mass entries.
        /// @param[in] p_next_storage Time of the next requested sample.
        /// @return Sampled state and the next sampling time.
        ExplicitResult solve(const AssemblySnapshot &p_assembly, const Tensor &p_gc, const Tensor &p_velocity,
                             const Tensor &p_inverse_mass, double p_next_storage) const;
        /// Applies the safety factor to the reference time step.
        /// @param[in] p_safety_factor Multiplier of the reference step.
        /// @return Estimated critical time step in seconds.
        static double critical_timestep(double p_safety_factor);
        /// Forms the reciprocal of the lumped reduced mass.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_indices Reduced mass matrix indices in COO order.
        /// @param[in] p_values Reduced mass matrix entries in COO order.
        /// @return Inverse diagonal masses in reduced order.
        static Tensor inverse_lumped_mass(const Tensor &p_gc, const Tensor &p_indices,
                                          const Tensor &p_values);

      private:
        double m_step, m_end, m_storage_interval;
    };
} // namespace torchfea
