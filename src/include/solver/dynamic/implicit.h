#pragma once
#include "solver/basesolver.h"
#include "solver/dynamic/result.h"

namespace torchfea
{
    /// Advances the model with Newmark integration and a Newton solve for each step.
    class DynamicImplicitSolver final : public BaseSolver
    {
      public:
        /// Configures the time integration and nonlinear iteration controls.
        /// @param[in] p_step Integration step in seconds.
        /// @param[in] p_end End time in seconds.
        /// @param[in] p_beta Newmark displacement integration coefficient.
        /// @param[in] p_gamma Newmark velocity integration coefficient.
        /// @param[in] p_iterations Maximum iterations per time step.
        /// @param[in] p_tolerance Residual tolerance for the nonlinear solve.
        DynamicImplicitSolver(double p_step, double p_end, double p_beta, double p_gamma,
                              int64_t p_iterations, double p_tolerance);
        /// Solves the time-discrete system for each successive displacement field.
        /// @param[in] p_assembly Model providing the residual and tangent.
        /// @param[in] p_gc Initial generalized coordinates.
        /// @param[in] p_velocity Initial generalized velocity.
        /// @param[in] p_mass_indices Sparse mass matrix indices in COO order.
        /// @param[in] p_mass_values Sparse mass matrix values in COO order.
        /// @param[in] p_assembly_gc Optional stored coordinates used for the final residual report.
        /// @return Time histories of all three generalized state fields.
        DynamicResult solve(const Assembly &p_assembly, const Tensor &p_gc, const Tensor &p_velocity,
                            const Tensor &p_mass_indices, const Tensor &p_mass_values,
                            const std::optional<Tensor> &p_assembly_gc) const;

      private:
        double m_step, m_end, m_beta, m_gamma;
        int64_t m_iterations;
        double m_tolerance;
    };
} // namespace torchfea
