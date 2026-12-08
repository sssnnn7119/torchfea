#pragma once
#include "solver/basesolver.h"
#include <optional>
#include <functional>
#include "model/assembly.h"
#include "solver/static/result.h"
#include "utils/tensor.h"
#include <iosfwd>
namespace torchfea
{
    /// Autograd inputs at one equilibrium of a load-Jacobian objective.
    struct JacobianSensitivityStep
    {
        Tensor m_gc;                   ///< Solved independent coordinates.
        std::vector<Tensor> m_columns; ///< Jacobian blocks in selected load order.
        Tensor m_placed_loads;                ///< Independent parameters of the selected loads.
        Tensor m_equilibrium_residual; ///< Residual on the original design graph.
        Tensor m_residual;             ///< Residual rebuilt with independent loads.
    };

    class StaticImplicitSolver : public BaseSolver
    {
      public:
        /// Copies the configured static solver with independent iteration state.
        std::unique_ptr<BaseSolver> clone() const override { return std::make_unique<StaticImplicitSolver>(*this); }
        /// Returns the persistent Newton and load increment controls.
        Fields _serialize() const override;
        double m_tol_error = 1e-5;
        int m_maximum_iteration = 10000;
        double m_initial_increment = 1, m_maximum_increment = 1, m_minimum_increment = 1e-4;
        double m_cutback_factor = 0.5, m_growth_factor = 1.5;
        int m_maximum_cutbacks = 12;
        mutable int m_iter_now = 0;
        double m_maximum_step_length = 1e10;
        mutable int m_low_alpha_count = 0;

        /// Validates load increment and cutback settings.
        void validate() const;

        /// Solves the scaled linear system using the reference direct/CG selection.
        /// @param[in] p_K_indices Sparse COO row and column indices.
        /// @param[in] p_K_values Uncoalesced tangent entries.
        /// @param[in] p_R Newton right-hand side.
        /// @param[in] p_alpha0 Previous accepted line-search scale.
        /// @param[in] p_dGC0 Previous Newton direction used by CG.
        /// @return Newton direction on the right-hand side device.
        Tensor _solve_linear_equation(const Tensor &p_K_indices, const Tensor &p_K_values, const Tensor &p_R,
                                      double p_alpha0, const Tensor &p_dGC0) const;

        /// Solves reduced equilibrium by Newton iteration with an energy line search.
        ///
        /// @param[in,out] p_analysis Initialized assembly with per-solve load factors.
        /// @param[in] p_GC0 Starting coordinates in reduced degree-of-freedom order.
        /// @param[in] p_log Optional stream borrowed for the duration of the solve.
        /// @return Nodal displacement, reduced coordinates and convergence statistics.
        /// @throws std::runtime_error If equilibrium or factorization fails.
        StaticResult solve(Assembly &p_analysis, const Tensor &p_GC0 = Tensor{},
                           std::optional<std::reference_wrapper<std::ostream>> p_log = std::nullopt) const override;

        /// Returns the reduced residual and the COO indices and values of its analytic tangent.
        ///
        /// @param[in] p_assembly Geometry, constraints and loads of the analysis.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_RGC Optional full state at which to assemble forces and tangent.
        /// @return Reduced residual and the COO indices and values of its analytic tangent.
        std::tuple<Tensor, Tensor, Tensor> get_stiffness_matrix(const Assembly &p_assembly,
                                                                const Tensor &p_gc, const Tensor &p_RGC = {}) const;
        /// Computes the load columns of dGC/dp at equilibrium, in the caller's load order.
        ///
        /// @param[in] p_assembly Geometry, constraints and loads of the analysis.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_columns Column indices in the requested order.
        /// @param[in] p_solve Optional solve using the factorization retained by the result.
        /// @return Load columns of dGC/dp at equilibrium, in the caller's load order.
        Tensor get_jacobian(const Assembly &p_assembly, const Tensor &p_gc, at::IntArrayRef p_columns,
                            const std::function<Tensor(const Tensor &)> &p_solve = {}) const;

        /// Solves K W = -dJ/dGC using the analytic tangent at the converged state.
        /// @param[in] p_assembly Model at the solved work conditions.
        /// @param[in] p_gc Converged generalized coordinates.
        /// @param[in] p_objective_gc Objective gradient in reduced coordinates.
        /// @return Adjoint vector in the same coordinate order.
        at::Tensor solve_adjoint(const Assembly &p_assembly, const at::Tensor &p_gc,
                                 const at::Tensor &p_objective_gc) const;
        /// Combines the direct objective derivative with the equilibrium adjoint contribution.
        ///
        /// @param[in] p_assembly Assembly at the solved work conditions and design.
        /// @param[in] p_gc Converged independent coordinates.
        /// @param[in] p_objective_gc Partial derivative of the objective with respect to GC.
        /// @param[in] p_objective_design Direct design derivative at fixed GC, undefined if absent.
        /// @param[in] p_work_derivative Computes the design derivative of W.T R at fixed GC and W.
        /// @return Total derivative in the shape and dtype of the design gradient.
        at::Tensor get_sensitivity(const Assembly &p_assembly, const at::Tensor &p_gc,
                                   const at::Tensor &p_objective_gc, const at::Tensor &p_objective_design,
                                   const std::function<at::Tensor(const at::Tensor &)> &p_work_derivative) const;
        /// Differentiates a scalar objective of the equilibrium coordinates and load Jacobian.
        /// @param[in] p_objective Objective on the retained autograd graph.
        /// @param[in] p_design Independent tensor of design variables.
        /// @param[in] p_step Solved state and residual graphs.
        /// @param[in] p_solve Linear solve using the state's factorized stiffness.
        /// @return Total objective derivative in the shape of the design.
        Tensor get_jacobian_sensitivity(const Tensor &p_objective, const Tensor &p_design,
                                        const JacobianSensitivityStep &p_step,
                                        const std::function<Tensor(const Tensor &)> &p_solve) const;

        /// Accumulates equilibrium adjoints for a joint objective over multiple load steps.
        /// @param[in] p_objective Joint scalar objective at fixed coordinates and Jacobians.
        /// @param[in] p_design Independent design tensor used for all equilibria.
        /// @param[in] p_steps Number of solved load steps in objective order.
        /// @param[in] p_next Restores the next step's working conditions, residual graphs and factors.
        /// @param[in] p_solve Linear solve using the current step's factorized stiffness.
        /// @return Total objective derivative in the shape of the design.
        Tensor get_jacobian_sensitivity_multistep(const Tensor &p_objective, const Tensor &p_design,
                                                  int64_t p_steps,
                                                  const std::function<JacobianSensitivityStep()> &p_next,
                                                  const std::function<Tensor(const Tensor &)> &p_solve) const;

        /// Collects objective partials with respect to the equilibrium and the requested load columns.
        ///
        /// @param[in] p_objective Scalar objective on the retained autograd graph.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_jacobians Equilibrium Jacobian blocks in selected load order.
        /// @return Objective partials with respect to the equilibrium and the requested load columns.
        static std::tuple<Tensor, Tensor> objective_partials(const Tensor &p_objective, const Tensor &p_gc,
                                                             at::TensorList p_jacobians);

        /// Computes the load-direction residual work and the associated stiffness-derivative right-hand side.
        ///
        /// @param[in] p_residual Assembled residual in the current coordinate basis.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @param[in] p_jacobian Derivative of the equilibrium coordinates with respect to the selected
        /// loads.
        /// @param[in] p_adjoint Solution of the equilibrium system.
        /// @return Load-direction residual work and the associated stiffness-derivative right-hand side.
        static std::tuple<Tensor, Tensor> jacobian_work(const Tensor &p_residual, const Tensor &p_gc,
                                                        const Tensor &p_loads, const Tensor &p_jacobian,
                                                        const Tensor &p_adjoint);

        /// Differentiates the work contraction with respect to the design tensor.
        ///
        /// @param[in] p_work Scalar residual work on the design graph.
        /// @param[in] p_design Tensor of design variables to differentiate.
        /// @return Work contraction with respect to the design tensor.
        static Tensor design_derivative(const Tensor &p_work, const Tensor &p_design);

      private:
        /// Advances the load factor and cuts back unsuccessful increments.
        /// @param[in,out] p_analysis Analysis supplying the current load factors and residuals.
        /// @param[in,out] p_GC Last accepted generalized coordinates.
        /// @param[in,out] p_result Iteration count and timings of the accepted state.
        /// @param[in] p_log Optional stream for iteration diagnostics.
        /// @return Last accepted continuation factor.
        double _solve_with_cutback(Assembly &p_analysis, Tensor &p_GC, StaticResult &p_result,
                                   std::optional<std::reference_wrapper<std::ostream>> p_log) const;
        /// Attempts a Newton solve at the current load factor.
        /// @param[in,out] p_potential Assembly supplying energy, residual and tangent.
        /// @param[in,out] p_gc Independent generalized coordinates.
        /// @param[in,out] p_trial State and diagnostics for this trial increment.
        /// @param[in] p_log Optional stream for iteration diagnostics.
        /// @return Whether the increment converged.
        bool _solve_iteration(Assembly &p_potential, Tensor &p_gc, StaticResult &p_trial,
                             std::optional<std::reference_wrapper<std::ostream>> p_log) const;
        /// Searches for a step satisfying the decrease condition on the total potential.
        /// @param[in,out] p_analysis Analysis for the current load increment.
        /// @param[in] p_GC Current independent coordinates.
        /// @param[in] p_direction Newton direction.
        /// @param[in] p_initial_energy Total potential at GC.
        /// @param[in] p_slope Directional derivative at GC.
        /// @return Step scale, trial energy and trial coordinates.
        std::tuple<double, double, Tensor> _line_search(Assembly &p_analysis, const Tensor &p_GC,
                                                      const Tensor &p_direction, double p_initial_energy, double p_slope) const;

        /// Prints the static iteration table and writes its DEBUG record.
        /// @param[in] p_iteration One-based nonlinear iteration number.
        /// @param[in] p_alpha Accepted line-search step size.
        /// @param[in] p_total Elapsed time in seconds for the current load increment.
        /// @param[in] p_energy Energy at the accepted state.
        /// @param[in] p_delta_energy Energy change for the iteration.
        /// @param[in] p_error Residual infinity norm.
        /// @param[in] p_times Assembly, linear solve, line search and total step durations in seconds.
        static void print_iteration(int64_t p_iteration, double p_alpha, double p_total, double p_energy,
                                    double p_delta_energy, double p_error, const std::array<double, 4> &p_times);
    };
} // namespace torchfea
