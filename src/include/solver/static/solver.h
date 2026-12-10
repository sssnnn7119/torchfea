#pragma once
#include "solver/base_solver.h"
#include "solver/static/result.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace torchfea
{
    /// Solves static equilibrium by Newton iteration, line search and load cutback.
    class StaticImplicitSolver : public BaseSolver
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(BaseSolver::m_archive_name, "StaticImplicitSolver");

        /// Constructs the static solver with the specified increment limits.
        ///
        /// @param[in] p_maximum_iteration Newton iteration limit per trial increment.
        /// @param[in] p_tol_error Absolute tolerance used for the equilibrium residual and displacement
        ///     correction.
        /// @param[in] p_initial_increment First trial load increment, in (0, 1].
        /// @param[in] p_maximum_increment Upper bound on the load increment, at most one.
        /// @param[in] p_minimum_increment Smallest permitted load increment, positive and at most the
        ///     maximum.
        /// @param[in] p_cutback_factor Multiplier in (0, 1) applied to a rejected increment.
        /// @param[in] p_growth_factor Multiplier of at least one applied to an accepted increment.
        /// @param[in] p_maximum_cutbacks Maximum number of rejected increments before returning the last
        ///     accepted state.
        explicit StaticImplicitSolver(int64_t p_maximum_iteration = 10000, double p_tol_error = 1e-5,
                                      double p_initial_increment = 1., double p_maximum_increment = 1.,
                                      double p_minimum_increment = 1e-4, double p_cutback_factor = .5,
                                      double p_growth_factor = 1.5, int64_t p_maximum_cutbacks = 12);
        /// Restores solver settings, including defaults for older archives.
        /// @param[in] p_data Tagged solver attributes.
        /// @return The static solver with its archived iteration and continuation settings.
        static std::shared_ptr<StaticImplicitSolver> _deserialize(const c10::IValue &p_data);

        /// Returns the backend used by the most recent Newton linear solve.
        ///
        /// @return not_run before a Newton linear solve; otherwise pardiso, sparselu or cg.
        std::string get_linear_solver_backend() const;

        /// Advances the static load and stores the last accepted equilibrium state.
        ///
        /// @param[in] p_GC0 Initial reduced coordinates [n_free]. An undefined tensor selects the
        ///     solver's retained full coordinates, projected through the assembly's current free masks.
        /// @param[in] p_need_jacobian Compute displacement derivatives with respect to load parameters
        ///     when true.
        /// @return Equilibrium result containing the last accepted coordinates and convergence flag.
        std::shared_ptr<BaseResult> solve(const torch::Tensor &p_GC0 = {},
                                          bool p_need_jacobian = false) override;
        /// Computes the equilibrium displacement derivative with respect to each requested load
        ///     parameter.
        ///
        /// @param[in,out] p_result Static equilibrium result supplying coordinates, work conditions and
        ///     cached factors.
        /// @param[in] p_load_names Ordered names of loads to differentiate. Omission selects all
        ///     registered loads.
        /// @return Load name to displacement derivative [n_free, load_parameter_count].
        std::map<std::string, torch::Tensor> get_jacobian(
            StaticResult &p_result, std::optional<std::vector<std::string>> p_load_names = {});
        /// Evaluates total potential energy at a reduced coordinate vector.
        ///
        /// @param[in] p_GC_now Reduced coordinates [n_free] at which to evaluate equilibrium.
        /// @return Scalar total potential energy.
        torch::Tensor get_total_energy(const torch::Tensor &p_GC_now) const;
        /// Evaluates the reduced equilibrium residual and stiffness.
        ///
        /// @param[in] p_GC_now Reduced coordinates [n_free] at which to evaluate equilibrium.
        /// @return Reduced residual R [n_free], COO K_indices [2, nnz] and K_values [nnz].
        std::array<torch::Tensor, 3> get_stiffness_matrix(const torch::Tensor &p_GC_now) const;
        /// Differentiates a displacement-dependent scalar objective using an adjoint solve.
        ///
        /// @param[in,out] p_fe_result Equilibrium result whose factors and graph are cleared on exit.
        /// @param[in] p_design_vars Design values used to create the local differentiation leaf.
        /// @param[in] p_apply_func Applies the differentiable design tensor to the assembly.
        /// @param[in] p_compute_objective_func Computes a scalar from the result and live assembly.
        /// @return Detached total objective gradient with the shape of p_design_vars.
        torch::Tensor get_sensitivity(
            StaticResult &p_fe_result, const torch::Tensor &p_design_vars,
            const std::function<void(Assembly &, const torch::Tensor &)> &p_apply_func,
            const std::function<torch::Tensor(StaticResult &, Assembly &)> &p_compute_objective_func);
        /// Differentiates an objective that uses one equilibrium displacement and load Jacobian.
        ///
        /// @param[in,out] p_fe_result Equilibrium result containing the requested work condition.
        /// @param[in] p_design_vars Design values used for differentiation.
        /// @param[in] p_load_names Ordered load names selecting columns of the Jacobian.
        /// @param[in] p_apply_func Applies the differentiable design tensor to the assembly.
        /// @param[in] p_compute_objective_func Computes a scalar from displacement and Jacobian.
        /// @return Detached total objective gradient in the input design shape.
        torch::Tensor get_jacobian_sensitivity(
            StaticResult &p_fe_result, const torch::Tensor &p_design_vars,
            const std::vector<std::string> &p_load_names,
            const std::function<void(Assembly &, const torch::Tensor &)> &p_apply_func,
            const std::function<torch::Tensor(StaticResult &, Assembly &)> &p_compute_objective_func);
        /// Accumulates Jacobian and displacement adjoints over the supplied equilibrium states.
        ///
        /// @param[in,out] p_fe_results Ordered references to results used by the objective.
        /// @param[in] p_design_vars Design values used for differentiation.
        /// @param[in] p_load_names Ordered load names selecting columns at each step.
        /// @param[in] p_apply_func Applies the differentiable design tensor to the assembly.
        ///     A mapping that updates load parameters is reapplied against each equilibrium work condition.
        /// @param[in] p_compute_objective_funcs Computes one scalar objective across all results.
        /// @return Detached total objective gradient in the input design shape.
        torch::Tensor get_jacobian_sensitivity_multistep(
            const std::vector<std::reference_wrapper<StaticResult>> &p_fe_results,
            const torch::Tensor &p_design_vars, const std::vector<std::string> &p_load_names,
            const std::function<void(Assembly &, const torch::Tensor &)> &p_apply_func,
            const std::function<torch::Tensor(const std::vector<std::reference_wrapper<StaticResult>> &,
                                              Assembly &)> &p_compute_objective_funcs);
        /// Newton iteration limit per trial increment.
        int64_t m_maximum_iteration;
        /// Absolute tolerance used for the equilibrium residual and displacement correction.
        double m_tol_error;
        /// First trial load increment, in (0, 1].
        double m_initial_increment;
        /// Upper bound on the load increment, at most one.
        double m_maximum_increment;
        /// Smallest permitted load increment, positive and at most the maximum.
        double m_minimum_increment;
        /// Multiplier in (0, 1) applied to a rejected increment.
        double m_cutback_factor;
        /// Multiplier of at least one applied to an accepted increment.
        double m_growth_factor;
        /// Maximum number of rejected increments before returning the last accepted state.
        int64_t m_maximum_cutbacks;

      private:
        friend class Serializable;
        /// Current Newton iteration number in the trial increment.
        int64_t m_iter_now = 0;
        /// Largest permitted component of a line-search displacement step.
        double m_maximum_step_length = 1e10;
        /// Consecutive previous step factors below 0.1 used to select the linear backend.
        int64_t m_low_alpha_count = 0;
        /// Actual backend used by the most recent Newton linear solve; transient, not archived.
        std::string m_linear_solver_backend = "not_run";

        /// Detaches tensor handles reachable from one model or result, preserving storage aliases.
        ///
        /// @tparam T Root model or result type.
        /// @param[in,out] p_obj Object whose retained autograd history is released.
        template <class T> static void _detach_recursive(T &p_obj);
        /// Updates the load factor on each continuation-aware load.
        ///
        /// @param[in] p_factor Load factor applied to continuation-aware loads.
        void _set_continuation_factor(double p_factor);
        /// Advances the load, retrying rejected increments at a smaller step.
        ///
        /// @param[in] p_GC Reduced coordinate vector [n_free] in the order of the active masks.
        /// @param[in] p_tol_error Absolute tolerance used for the equilibrium residual and displacement
        ///     correction.
        /// @return GC_accepted, elapsed seconds, last accepted time_items, convergence flag and
        ///     accepted_factor.
        std::tuple<torch::Tensor, double, std::map<std::string, std::vector<double>>, bool, double>
        _solve_with_cutback(const torch::Tensor &p_GC, double p_tol_error);
        /// Backtracks along a Newton direction until the sufficient-decrease condition holds.
        ///
        /// @param[in] p_GC0 Initial reduced coordinates [n_free] for this line-search step.
        /// @param[in] p_dGC Proposed Newton displacement correction [n_free].
        /// @param[in] p_R Residual vector [n_free], or the signed right-hand side for the linear solve.
        /// @param[in] p_energy0 Potential energy at the initial line-search point.
        /// @return Accepted alpha, detached GCnew and its detached energy_new.
        std::tuple<double, torch::Tensor, torch::Tensor> _line_search(const torch::Tensor &p_GC0,
                                                                      torch::Tensor p_dGC,
                                                                      const torch::Tensor &p_R,
                                                                      const torch::Tensor &p_energy0) const;
        /// Performs Newton iterations at one fixed trial load factor.
        ///
        /// @param[in] p_GC Reduced coordinate vector [n_free] in the order of the active masks.
        /// @param[in] p_tol_error Absolute tolerance used for the equilibrium residual and displacement
        ///     correction.
        /// @return Final GC, elapsed seconds, per-iteration time_items and trial convergence flag.
        std::tuple<torch::Tensor, double, std::map<std::string, std::vector<double>>, bool> _solve_iteration(
            torch::Tensor p_GC, double p_tol_error);
        /// Scales the tangent system and solves for a displacement correction.
        ///
        /// @param[in] p_K_indices Zero-based COO row and column indices [2, nnz] of the tangent.
        /// @param[in] p_K_values Tangent entries [nnz] in the order of the COO indices.
        /// @param[in] p_R Residual vector [n_free], or the signed right-hand side for the linear solve.
        /// @param[in] p_iter_now Current Newton iteration number in the trial increment.
        /// @param[in] p_alpha0 Previous line-search factor used to select the direct or iterative
        ///     backend.
        /// @param[in] p_dGC0 Initial displacement correction for the iterative linear solve.
        /// @param[in] p_tol_error Absolute tolerance used for the equilibrium residual and displacement
        ///     correction.
        /// @return Newton displacement correction in the residual dtype.
        torch::Tensor _solve_linear_equation(const torch::Tensor &p_K_indices,
                                             const torch::Tensor &p_K_values, const torch::Tensor &p_R,
                                             int64_t p_iter_now = 0, std::optional<double> p_alpha0 = {},
                                             torch::Tensor p_dGC0 = {}, double p_tol_error = 1e-8);
    };
} // namespace torchfea
