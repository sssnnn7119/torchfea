#pragma once
#include "assembly/assembly.h"
#include "solver/static/result.h"

#include <functional>
#include <optional>
#include <string>

namespace torchfea
{
    /// Newton convergence and adaptive load increments.
    struct StaticOptions
    {
        int m_maximum_iteration = 10000;    ///< Maximum Newton iterations per trial.
        double m_tolerance = 1e-5;          ///< Equilibrium residual tolerance.
        double m_initial_increment = 1.;    ///< Initial load fraction.
        double m_maximum_increment = 1.;    ///< Largest load fraction per trial.
        double m_minimum_increment = 1e-4;  ///< Smallest retry fraction.
        double m_cutback_factor = .5;       ///< Step reduction after a failed trial.
        double m_growth_factor = 1.5;       ///< Step growth after a successful trial.
        int m_maximum_cutbacks = 12;        ///< Maximum cutbacks per work condition.
        std::vector<torch::Device>
            m_worker_devices;  ///< One device per worker; empty runs one worker on CPU.
    };

    /// Solves the named work-condition tree on the configured assembly devices.
    class StaticImplicitSolver
    {
    public:
        /// Constructs a static solver with Newton and continuation controls.
        ///
        /// @param[in] p_options Newton and continuation controls.
        explicit StaticImplicitSolver(StaticOptions p_options = {});

        /// Reports the backend used by the latest Newton linear solve.
        ///
        /// @return Actual sparse solver backend, or not_run before a linear solve in the latest analysis.
        std::string get_linear_solver_backend() const;

        /// @return One device per worker in scheduling order, including repeated devices.
        const std::vector<torch::Device> &get_worker_devices() const noexcept
        {
            return this->m_options.m_worker_devices;
        }

        /// Lists registered work conditions in their solve order.
        ///
        /// @return Independent sequence of step names.
        std::vector<std::string> get_step_names() const;

        /// Looks up a work condition's parent in the task tree.
        ///
        /// @param[in] p_name Registered work-condition name.
        /// @return Parent name, or no value for a root condition.
        std::optional<std::string> get_parent(const std::string &p_name) const;

        /// Looks up a named load target and its latest converged displacements.
        ///
        /// @param[in] p_name Name of an existing step.
        /// @return Target parameters and latest converged coordinates.
        const WorkCondition &get_step(const std::string &p_name) const;

        /// Registers an absolute load target and its earlier parent step.
        ///
        /// @param[in] p_step Named target for this step.
        /// @param[in] p_parent Earlier step name. Defaults to the previous step.
        void add_step(WorkCondition p_step, std::optional<std::string> p_parent = {});

        /// Schedules ready steps on the configured workers and returns results in registration order.
        ///
        /// @param[in,out] p_assembly Model supplying component definitions and parameters for each worker device.
        /// @param[in] p_gc0 Optional root initial guess.
        /// @return Results in insertion order. A skipped descendant has undefined coordinates.
        std::vector<StaticResult> solve(Assembly &p_assembly, const torch::Tensor &p_gc0 = {});

        /// Runs the step tree on the prepared worker runtimes.
        /// @param[in,out] p_assembly Model just prepared for this solver.
        /// @param[in] p_gc0 Optional root initial displacement.
        /// @return Static results in registered step order.
        std::vector<StaticResult> solve_prepared(Assembly &p_assembly, const torch::Tensor &p_gc0);

        /// Evaluates a scalar objective's total design gradient by an adjoint solve.
        ///
        /// @param[in,out] p_assembly Model used for the converged solve.
        /// @param[in] p_name Converged target for the objective.
        /// @param[in] p_design Design values at the solved equilibrium.
        /// @param[in] p_apply_design Assigns supplied design values to model parameters.
        /// @param[in] p_objective Scalar objective of the runtime and reduced coordinates.
        /// @return Total design gradient including implicit equilibrium response.
        torch::Tensor get_sensitivity(
            Assembly &p_assembly, const std::string &p_name, const torch::Tensor &p_design,
            const std::function<void(const torch::Tensor &)> &p_apply_design,
            const std::function<torch::Tensor(const AssemblyRuntime &, const torch::Tensor &)> &p_objective);

    private:
        /// Newton progress and backend policy local to one work condition.
        struct IterationState
        {
            int64_t m_iter_now = 0;             ///< Iteration in the current increment.
            int64_t m_low_alpha_count = 0;      ///< Consecutive small line-search multipliers.
            std::string m_backend = "not_run";  ///< Actual backend used for this step.
            std::string m_label;                ///< Work condition and device for concurrent progress rows.
        };

        StaticOptions m_options;                                  ///< Newton and increment controls.
        std::vector<WorkCondition> m_steps;                       ///< Insertion-ordered conditions.
        std::vector<std::optional<size_t>> m_parents;             ///< Earlier parent indices.
        std::map<std::string, size_t> m_indices;                  ///< Lookup by unique name.
        std::weak_ptr<const Assembly> m_assembly;               ///< Model of the latest solve.
        std::unordered_map<torch::Device, uint64_t> m_revisions;  ///< Geometry versions at equilibrium.
        std::string m_linear_solver_backend = "not_run";          ///< Last solved step in registration order.

        /// Solves one eligible step using private load and iteration state.
        ///
        /// @param[in,out] p_runtime Worker context sharing prepared device geometry.
        /// @param[in] p_index Registered work condition.
        /// @param[in] p_initial Root guess or accepted parent coordinates.
        /// @return Accepted CPU equilibrium state and its execution device.
        StaticResult _solve_step(AssemblyRuntime &p_runtime, size_t p_index, const torch::Tensor &p_initial);

        /// Solves the diagonally scaled Newton system.
        /// @param[in,out] p_state Current step iteration and backend history.
        /// @param[in] p_K_indices Reduced COO row and column indices.
        /// @param[in] p_K_values Reduced tangent entries.
        /// @param[in] p_R Negative equilibrium residual.
        /// @param[in] p_alpha0 Previous line-search multiplier.
        /// @param[in] p_dGC0 Previous displacement direction for CG initialization.
        /// @return Unscaled displacement correction.
        torch::Tensor _solve_linear_equation(IterationState &p_state, const torch::Tensor &p_K_indices,
                                             const torch::Tensor &p_K_values, const torch::Tensor &p_R,
                                             double p_alpha0, const torch::Tensor &p_dGC0);

        /// Backtracks the Newton direction against the energy decrease and displacement bounds.
        /// @param[in] p_runtime Prepared equilibrium model.
        /// @param[in] p_GC0 Current displacements.
        /// @param[in] p_dGC Trial displacement correction.
        /// @param[in] p_R Equilibrium residual.
        /// @param[in] p_energy0 Current potential energy.
        /// @return Accepted multiplier, displacement and energy.
        std::tuple<double, torch::Tensor, torch::Tensor>
        _line_search(const AssemblyRuntime &p_runtime, const torch::Tensor &p_GC0, torch::Tensor p_dGC,
                     const torch::Tensor &p_R, const torch::Tensor &p_energy0) const;

        /// Solves equilibrium at the current load using Newton iteration and backtracking.
        ///
        /// @param[in] p_runtime Calculation runtime resolving geometry, named targets and global indices.
        /// @param[in,out] p_state Current step iteration and backend history.
        /// @param[in,out] p_gc Flat independent displacement vector on the runtime device, float64.
        /// @return True when the equilibrium residual satisfies the configured tolerance.
        bool _iterate(const AssemblyRuntime &p_runtime, torch::Tensor &p_gc, IterationState &p_state);
    };
}  // namespace torchfea
