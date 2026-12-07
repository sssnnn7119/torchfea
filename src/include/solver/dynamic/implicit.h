#pragma once
#include "solver/basesolver.h"
#include "solver/dynamic/result.h"
#include "types/sparse.h"

namespace torchfea
{
    class AssemblyAnalysis;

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
        DynamicResult solve(const AssemblySnapshot &p_assembly, const Tensor &p_gc, const Tensor &p_velocity,
                            const Tensor &p_mass_indices, const Tensor &p_mass_values,
                            const std::optional<Tensor> &p_assembly_gc) const;

      private:
        /// Solves one implicit displacement increment.
        /// @param[in,out] p_potential AssemblySnapshot potential supplying energy, residual and tangent.
        /// @param[in] p_previous State at the preceding step.
        /// @param[in] p_predictor Predicted generalized displacement for the time step.
        /// @param[in] p_inertia Effective mass operator for the time-discrete system.
        /// @param[in,out] p_potential_energy AssemblyAnalysis energy at the displacement iterate.
        /// @param[in,out] p_report_coordinates Coordinates retained for solver diagnostics.
        /// @return Accepted displacement at the end of the increment.
        Vector displacement_step(AssemblyAnalysis &p_potential, const Vector &p_previous, const Vector &p_predictor,
                                 const Sparse &p_inertia, double &p_potential_energy,
                                 std::optional<Vector> &p_report_coordinates) const;
        /// Prints the Newmark iteration table.
        /// @param[in] p_iteration One-based nonlinear iteration number.
        /// @param[in] p_alpha Accepted line-search step size.
        /// @param[in] p_total Elapsed time in seconds for the current time step.
        /// @param[in] p_energy Energy at the accepted state.
        /// @param[in] p_error Residual infinity norm.
        /// @param[in] p_times AssemblySnapshot, linear solve, line search and total step durations in seconds.
        static void print_iteration(int64_t p_iteration, double p_alpha, double p_total, double p_energy,
                                    double p_error, const std::array<double, 4> &p_times);

        double m_step, m_end, m_beta, m_gamma;
        int64_t m_iterations;
        double m_tolerance;
    };
} // namespace torchfea
