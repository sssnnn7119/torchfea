#pragma once
#include "solver/task_scheduler.h"
#include "solver/static/result.h"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace torchfea
{
    /// Initial reduced displacements keyed by root work-condition name. Missing roots start at zero.
    using InitialGC = std::map<std::string, torch::Tensor>;

    /// Newton convergence and adaptive load increments.
    struct StaticOptions
    {
        int m_maximum_iteration = 10000;             ///< Stop when the completed Newton count exceeds this limit.
        double m_tolerance = 1e-5;                   ///< Equilibrium residual tolerance.
        double m_initial_increment = 1.;             ///< Initial load fraction.
        double m_maximum_increment = 1.;             ///< Largest load fraction per trial.
        double m_minimum_increment = 1e-4;           ///< Smallest retry fraction.
        double m_cutback_factor = .5;                ///< Step reduction after a failed trial.
        double m_growth_factor = 1.5;                ///< Step growth after a successful trial.
        int m_maximum_cutbacks = 12;                 ///< Maximum cutbacks per work condition.
        std::vector<torch::Device> m_worker_devices; ///< One device per worker; empty runs one worker on CPU.
        double m_maximum_step_length = 1e10;         ///< Maximum absolute displacement update in a line search.

        /// Checks the Newton and load-increment controls before solving or exporting a step.
        void validate() const;

        /// Writes Newton controls, increment limits and worker devices.
        /// @param[in,out] p_out Solver archive member.
        void serialize(archive::Writer &p_out) const;

        /// Reads the settings stored before the work-condition tree.
        /// @param[in,out] p_in Solver archive member.
        /// @return Solver options including the original worker devices.
        static StaticOptions deserialize(archive::Reader &p_in);
    };

    /// Solves the named work-condition tree on the configured assembly devices.
    class StaticImplicitSolver
    {
    public:
        /// Constructs a static solver with Newton and continuation controls.
        ///
        /// @param[in] p_options Newton and continuation controls.
        explicit StaticImplicitSolver(StaticOptions p_options = {});

        /// Writes solver settings and each step's parent and complete target load parameters.
        /// @param[in,out] p_out Solver member of a model archive.
        void serialize(archive::Writer &p_out) const;

        /// Restores the solver and its ordered work-condition tree.
        /// @param[in,out] p_in Solver member of a model archive.
        /// @param[in] p_devices Optional replacement worker devices.
        /// @return Configured solver, or an empty pointer for an unknown parameter type.
        static std::unique_ptr<StaticImplicitSolver> deserialize(archive::Reader &p_in,
                                                                 std::vector<torch::Device> p_devices = {});

        /// Reports the backend used by the latest Newton linear solve.
        ///
        /// @return Actual sparse solver backend, or not_run before a linear solve in the latest analysis.
        std::string get_linear_solver_backend() const;

        /// @return Number of registered work conditions, including unsolved steps.
        size_t get_step_count() const noexcept { return this->m_steps.size(); }

        /// Reads a registered name without copying the full task list.
        ///
        /// @param[in] p_index Zero-based index in registration order.
        /// @return Name borrowed until a new step is registered or the solver is destroyed.
        const std::string &get_step_name(size_t p_index) const { return this->m_steps.at(p_index).m_condition.m_name; }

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
        const WorkCondition &get_step(const std::string &p_name) const
        {
            return this->m_steps.at(this->m_indices.at(p_name)).m_condition;
        }

        /// Reads all outcomes from the latest solve, including failed and skipped steps.
        ///
        /// @return Latest results in registration order, empty before the first solve.
        const std::vector<StaticResult> &get_results() const noexcept { return this->m_results; }

        /// Looks up a step in the latest solve, including failed and skipped steps.
        ///
        /// @param[in] p_name Step included in the latest solve.
        /// @return Equilibrium on convergence, or step status on failure or skip.
        /// @throws c10::Error If the step is unknown or has no result yet.
        const StaticResult &get_result(const std::string &p_name) const;

        /// Adds a named work condition. An explicit parent creates a branch from an earlier equilibrium.
        ///
        /// @param[in] p_step Named target for this step.
        /// @param[in] p_parent Earlier step name. Omit to start an independent root from the initial state.
        void add_step(WorkCondition p_step, std::optional<std::string> p_parent = {});

        /// Replaces the initial displacements for subsequent solves. An empty map resets all roots to zero.
        ///
        /// @param[in] p_initial_guess Finite float64 vectors keyed by root name. The solver retains
        ///     independent CPU values until replaced. Children inherit their parent's equilibrium.
        void set_initial_guess(InitialGC p_initial_guess);

    private:
        /// Newton progress and backend policy local to one work condition.
        struct IterationState
        {
            int64_t m_iter_now = 0;            ///< Iteration in the current increment.
            int64_t m_low_alpha_count = 0;     ///< Consecutive small line-search multipliers.
            std::string m_backend = "not_run"; ///< Actual backend used for this step.
            std::string m_label;               ///< Work condition and device for concurrent progress rows.
        };

        InitialGC m_initial_guess;                ///< Root displacements for this solver, excluded from model archives.
        StaticOptions m_options;                  ///< Newton and increment controls.
        std::vector<TaskScheduler::Step> m_steps; ///< Insertion-ordered conditions.
        std::vector<StaticResult> m_results;      ///< Snapshots from the most recent solve.
        std::map<std::string, size_t> m_indices;  ///< Lookup by unique name.

        /// Releases results before a model change or a new solve.
        void clear_results() { this->m_results.clear(); }

        /// Assigns workers in device configuration order, solves the tree and records accepted equilibria.
        ///
        /// @param[in,out] p_models Borrowed device registry. The first worker uses its device's load state and RGC.
        /// @return Results in registration order, with displacement tensors only for converged steps.
        std::vector<StaticResult> solve(const std::unordered_map<torch::Device, std::shared_ptr<Assembly>> &p_models);

        /// Advances one work condition, retrying failed increments from the last accepted equilibrium at a smaller
        /// step.
        ///
        /// @param[in,out] p_assembly Worker context sharing prepared device geometry.
        /// @param[in] p_index Registered work condition.
        /// @param[in] p_GC Root guess or accepted parent coordinates. An undefined root guess starts at zero.
        /// @param[in] p_label Task, worker and device prefix for concurrent logs.
        /// @return Equilibrium at the target or failure status with diagnostics.
        StaticResult _solve_with_cutback(Assembly &p_assembly, size_t p_index, const torch::Tensor &p_GC,
                                         const std::string &p_label) const;

        /// Backtracks the Newton direction against the energy decrease and displacement bounds.
        ///
        /// @param[in] p_assembly Prepared equilibrium model.
        /// @param[in] p_GC0 Current displacements.
        /// @param[in] p_dGC Trial displacement correction.
        /// @param[in] p_R Equilibrium residual.
        /// @param[in] p_energy0 Current potential energy.
        /// @param[in] p_label Task, worker and device prefix for concurrent logs.
        /// @return Step multiplier, trial GC and energy. A zero multiplier keeps the starting state.
        std::tuple<double, torch::Tensor, torch::Tensor> _line_search(const Assembly &p_assembly,
                                                                      const torch::Tensor &p_GC0, torch::Tensor p_dGC,
                                                                      const torch::Tensor &p_R,
                                                                      const torch::Tensor &p_energy0,
                                                                      const std::string &p_label) const;

        /// Solves equilibrium at the current load using Newton iteration and backtracking.
        ///
        /// @param[in] p_assembly Worker model with the current load increment applied.
        /// @param[in,out] p_GC Reduced displacements on the worker device.
        /// @param[in,out] p_state Step-local iteration count and linear solver history.
        /// @return True when the equilibrium residual satisfies the configured tolerance.
        bool _solve_iteration(const Assembly &p_assembly, torch::Tensor &p_GC, IterationState &p_state) const;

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
                                             const torch::Tensor &p_K_values, const torch::Tensor &p_R, double p_alpha0,
                                             const torch::Tensor &p_dGC0) const;

        friend class FEAController;
    };
} // namespace torchfea
