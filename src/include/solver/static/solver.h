#pragma once
#include "assembly/assembly.h"
#include "solver/static/result.h"

#include <functional>
#include <map>
#include <optional>
#include <string>

namespace torchfea
{
    /// Newton convergence and adaptive load increments.
    struct StaticOptions
    {
        int m_maximum_iteration = 10000;    ///< Stop when the completed Newton count exceeds this limit.
        double m_tolerance = 1e-5;          ///< Equilibrium residual tolerance.
        double m_initial_increment = 1.;    ///< Initial load fraction.
        double m_maximum_increment = 1.;    ///< Largest load fraction per trial.
        double m_minimum_increment = 1e-4;  ///< Smallest retry fraction.
        double m_cutback_factor = .5;       ///< Step reduction after a failed trial.
        double m_growth_factor = 1.5;       ///< Step growth after a successful trial.
        int m_maximum_cutbacks = 12;        ///< Maximum cutbacks per work condition.
        std::vector<torch::Device>
            m_worker_devices;  ///< One device per worker; empty runs one worker on CPU.
        double m_maximum_step_length = 1e10; ///< Maximum absolute displacement update in a line search.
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

        /// Exposes the continuation, convergence and worker settings of this solver.
        ///
        /// @return Solver controls used to prepare this analysis.
        const StaticOptions &get_options() const noexcept { return this->m_options; }

        /// Lists steps in registration order, which may differ from worker completion order.
        ///
        /// @return Independent sequence of step names.
        std::vector<std::string> get_step_names() const;

        /// Looks up a work condition's parent in the task tree.
        ///
        /// @param[in] p_name Registered work-condition name.
        /// @return Parent name, or no value for a root condition.
        std::optional<std::string> get_parent(const std::string &p_name) const;

        /// Retrieves the registered target parameters for one work condition independently of its solve status.
        ///
        /// @param[in] p_name Name of an existing step.
        /// @return Registered work condition, independent of solve state.
        const WorkCondition &get_step(const std::string &p_name) const;

        /// Reads all outcomes from the latest solve, including failed and skipped steps.
        ///
        /// @return Latest results in registration order, empty before the first solve.
        const std::vector<StaticResult> &get_results() const noexcept { return this->m_results; }

        /// Looks up a step in the latest solve, including partial or skipped outcomes.
        ///
        /// @param[in] p_name Step included in the latest solve.
        /// @return Last accepted state, including partial or skipped steps.
        /// @throws std::out_of_range If the step name is unknown.
        /// @throws c10::Error If the step has no result yet.
        const StaticResult &get_result(const std::string &p_name) const;

        /// Adds a named work condition. An explicit parent creates a branch from an earlier equilibrium.
        ///
        /// @param[in] p_step Named target for this step.
        /// @param[in] p_parent Earlier step name. Omit to start an independent root from the initial state.
        void add_step(WorkCondition p_step, std::optional<std::string> p_parent = {});

        /// Builds and numbers each device runtime once and schedules steps as their parents converge.
        ///
        /// @param[in,out] p_assembly Model supplying component definitions and parameters for each worker device.
        /// @param[in] p_gc0 Optional root initial guess.
        /// @return Results in insertion order. A skipped descendant has undefined coordinates.
        std::vector<StaticResult> solve(Assembly &p_assembly, torch::Tensor p_gc0 = {});

        /// Solves the tree with independent initial displacements keyed by work-condition name.
        /// @param[in,out] p_assembly Working assembly to evaluate.
        /// @param[in] p_gc0 Root names mapped to float64 vectors [num_gc]. Omitted roots start at zero.
        /// @throws c10::Error For unknown names, child names or invalid displacement vectors.
        /// @return Accepted states in registration order.
        std::vector<StaticResult> solve(Assembly &p_assembly, std::map<std::string, torch::Tensor> p_gc0);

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
        std::vector<StaticResult> m_results;                     ///< Snapshots from the most recent solve.
        std::vector<std::optional<size_t>> m_parents;             ///< Earlier parent indices.
        std::map<std::string, size_t> m_indices;                  ///< Lookup by unique name.
        std::weak_ptr<const Assembly> m_assembly;               ///< Model of the latest solve.
        std::unordered_map<torch::Device, uint64_t> m_revisions;  ///< Geometry versions at equilibrium.
        std::string m_linear_solver_backend = "not_run";          ///< Last solved step in registration order.

        /// Advances one work condition, retrying failed increments from the last accepted equilibrium at a smaller
        /// step.
        ///
        /// @param[in,out] p_runtime Worker context sharing prepared device geometry.
        /// @param[in] p_index Registered work condition.
        /// @param[in] p_GC Root guess or accepted parent coordinates.
        /// @param[in] p_label Task, worker and device prefix for concurrent logs.
        /// @return Last accepted CPU state, reached load fraction, convergence flag and execution device.
        StaticResult _solve_with_cutback(AssemblyRuntime &p_runtime, size_t p_index,
                                         const torch::Tensor &p_GC, const std::string &p_label) const;

        /// Backtracks the Newton direction against the energy decrease and displacement bounds.
        ///
        /// @param[in] p_runtime Prepared equilibrium model.
        /// @param[in] p_GC0 Current displacements.
        /// @param[in] p_dGC Trial displacement correction.
        /// @param[in] p_R Equilibrium residual.
        /// @param[in] p_energy0 Current potential energy.
        /// @param[in] p_label Task, worker and device prefix for concurrent logs.
        /// @return Step multiplier, trial GC and energy. A zero multiplier keeps the starting state.
        std::tuple<double, torch::Tensor, torch::Tensor>
        _line_search(const AssemblyRuntime &p_runtime, const torch::Tensor &p_GC0, torch::Tensor p_dGC,
                     const torch::Tensor &p_R, const torch::Tensor &p_energy0, const std::string &p_label) const;

        /// Solves equilibrium at the current load using Newton iteration and backtracking.
        ///
        /// @param[in] p_runtime Calculation runtime resolving geometry, named targets and global indices.
        /// @param[in,out] p_GC Reduced displacements on the runtime device.
        /// @param[in,out] p_state Step-local iteration count and linear solver history.
        /// @return True when the equilibrium residual satisfies the configured tolerance.
        bool _solve_iteration(const AssemblyRuntime &p_runtime, torch::Tensor &p_GC,
                              IterationState &p_state) const;

        /// Solves the diagonally scaled Newton system and records which linear backend supplied the correction.
        ///
        /// @param[in,out] p_state Current step iteration and backend history.
        /// @param[in] p_K_indices Reduced COO row and column indices.
        /// @param[in] p_K_values Reduced tangent entries.
        /// @param[in] p_R Negative equilibrium residual.
        /// @param[in] p_alpha0 Previous line-search multiplier.
        /// @param[in] p_dGC0 Previous displacement direction for CG initialization.
        /// @return Unscaled displacement correction.
        torch::Tensor _solve_linear_equation(IterationState &p_state, const torch::Tensor &p_K_indices,
                                             const torch::Tensor &p_K_values, const torch::Tensor &p_R,
                                             double p_alpha0, const torch::Tensor &p_dGC0) const;

        friend class StaticSensitivityAnalyzer;
    };
}  // namespace torchfea
