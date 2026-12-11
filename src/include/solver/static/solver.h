#pragma once
#include "assembly/assembly.h"
#include "solver/static/result.h"
#include <functional>
#include <optional>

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
        int m_maximum_cutbacks = 12;        ///< Maximum consecutive cutbacks.
    };

    /// Solves the named work-condition tree on an assembly runtime.
    class StaticImplicitSolver
    {
    public:
        /// Constructs a static solver with Newton and continuation controls.
        ///
        /// @param[in] p_options Newton and continuation controls.
        explicit StaticImplicitSolver(StaticOptions p_options = {});

        /// Lists registered work conditions in their solve order.
        ///
        /// @return Independent sequence of step names.
        std::vector<std::string> get_step_names() const;

        /// Looks up a work condition's parent in the task tree.
        ///
        /// @param[in] p_name Registered work-condition name.
        /// @return Parent name, or no value for a root condition.
        std::optional<std::string> get_parent(const std::string &p_name) const;

        /// Registers an absolute load target and its earlier parent step.
        ///
        /// @param[in] p_step Named target for this step.
        /// @param[in] p_parent Earlier step name. Defaults to the previous step.
        void add_step(WorkCondition p_step, std::optional<std::string> p_parent = {});

        /// Solves all registered steps in insertion order.
        ///
        /// @param[in,out] p_runtime Runtime receiving each step.
        /// @param[in] p_gc0 Optional root initial guess.
        /// @return Results in insertion order. A skipped descendant has undefined coordinates.
        std::vector<StaticResult> solve(AssemblyRuntime &p_runtime, const torch::Tensor &p_gc0 = {});

        /// Looks up a named load target and its latest converged displacements.
        ///
        /// @param[in] p_name Name of an existing step.
        /// @return Target parameters and latest converged coordinates.
        const WorkCondition &get_step(const std::string &p_name) const;

        /// Evaluates a scalar objective's total design gradient by an adjoint solve.
        ///
        /// @param[in,out] p_runtime Runtime holding the graph-connected design inputs.
        /// @param[in] p_name Converged target for the objective.
        /// @param[in] p_design Caller tensor used by the model's parameters.
        /// @param[in] p_objective Scalar objective of the runtime and reduced coordinates.
        /// @return Total design gradient including implicit equilibrium response.
        torch::Tensor get_sensitivity(
            AssemblyRuntime &p_runtime, const std::string &p_name, const torch::Tensor &p_design,
            const std::function<torch::Tensor(const AssemblyRuntime &, const torch::Tensor &)> &p_objective);

    private:
        StaticOptions m_options;                       ///< Newton and increment controls.
        std::vector<WorkCondition> m_steps;            ///< Insertion-ordered conditions.
        std::vector<std::optional<size_t>> m_parents;  ///< Earlier parent indices.
        std::map<std::string, size_t> m_indices;       ///< Lookup by unique name.
        std::vector<StaticResult> m_results;           ///< States of the last solve.
        const AssemblyRuntime *m_runtime = nullptr;    ///< Runtime of the latest solve.
        uint64_t m_revision = 0;                       ///< Geometry revision at equilibrium.
        /// Solves equilibrium at the current load using Newton iteration and backtracking.
        ///
        /// @param[in] p_runtime Calculation runtime resolving geometry, named targets and global indices.
        /// @param[in,out] p_gc Flat independent displacement vector on the runtime device, float64.
        /// @return True when the equilibrium residual satisfies the configured tolerance.
        bool _iterate(const AssemblyRuntime &p_runtime, torch::Tensor &p_gc) const;
    };
}  // namespace torchfea
