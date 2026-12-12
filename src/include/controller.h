#pragma once

#include "assembly/assembly.h"
#include "solver/static/solver.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace torchfea
{
    /// Owns the assembly model and its static solver.
    class FEAController final
    {
    public:
        /// Retains the definition tree and configures the initial solver.
        ///
        /// @param[in] p_definition Complete definition tree owned by the controller.
        /// @param[in] p_options Initial static solver options.
        explicit FEAController(AssemblyDefinition p_definition, StaticOptions p_options = {});

        FEAController(const FEAController &) = delete;

        FEAController &operator=(const FEAController &) = delete;

        /// Destroys the solver before the assembly and its named parts.
        ~FEAController();

        /// @return Source definition used to construct the next assembly.
        AssemblyDefinition &get_definition() noexcept { return this->m_assembly_def; }

        /// @return Read-only source definition, available before the first solve.
        const AssemblyDefinition &get_definition() const noexcept { return this->m_assembly_def; }

        /// @return Whether a model has been explicitly built or prepared for a solve.
        bool has_assembly() const noexcept { return static_cast<bool>(this->m_assembly); }

        /// Looks up a named part model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed until the next build or solve.
        Part &get_part(const std::string &p_name);

        const Part &get_part(const std::string &p_name) const;

        /// Provides access to the current assembly for this analysis.
        ///
        /// @return Current assembly, borrowed until the next build or solve.
        Assembly &get_assembly();

        /// Provides read-only access to the current assembly.
        ///
        /// @return Current assembly, borrowed until the next build or solve.
        const Assembly &get_assembly() const;

        /// Provides access to the owned solver for named work-condition configuration.
        ///
        /// @return Solver borrowed until replacement or controller destruction.
        StaticImplicitSolver &get_solver();

        /// Provides read-only access to the owned solver and its latest work-condition states.
        ///
        /// @return Solver borrowed until replacement or controller destruction.
        const StaticImplicitSolver &get_solver() const;

        /// Replaces the owned static solver by transferring exclusive ownership.
        ///
        /// @param[in] p_solver Required solver whose ownership is transferred with std::move.
        void set_solver(std::unique_ptr<StaticImplicitSolver> p_solver);

        /// Builds and links a fresh model for inspection or numerical preparation.
        /// @return New assembly, borrowed until the next build or solve.
        Assembly &build_assembly();

        /// Rebuilds and links the complete model, prepares worker runtimes and solves the configured steps.
        /// @param[in] p_gc0 Optional root initial displacement vector.
        /// @return Static results in registered step order.
        std::vector<StaticResult> initialize(const torch::Tensor &p_gc0 = {});

        /// Solves the owned solver's work-condition tree on its configured worker devices.
        ///
        /// @param[in] p_gc0 Optional root initial displacement vector, float64 on the runtime device.
        /// @return Accepted static states in registered step order, as supplied by the solver.
        std::vector<StaticResult> solve(const torch::Tensor &p_gc0 = {});

        /// Evaluates a scalar objective's total design gradient through the owned static solver.
        ///
        /// @param[in] p_name Converged work-condition name from the latest solve.
        /// @param[in] p_design Design values at the solved equilibrium.
        /// @param[in] p_apply_design Assigns supplied design values to model parameters.
        /// @param[in] p_objective Scalar objective of the runtime and independent displacements.
        /// @return Total design gradient with the same shape as p_design.
        torch::Tensor get_sensitivity(
            const std::string &p_name, const torch::Tensor &p_design,
            const std::function<void(const torch::Tensor &)> &p_apply_design,
            const std::function<torch::Tensor(const AssemblyRuntime &, const torch::Tensor &)> &p_objective);

    private:
        AssemblyDefinition m_assembly_def;              ///< Persistent inputs for each new analysis.
        std::shared_ptr<Assembly> m_assembly;           ///< Current model, replaced on each build or solve.
        std::unique_ptr<StaticImplicitSolver> m_solver; ///< Solver destroyed before its model.
    };
} // namespace torchfea
